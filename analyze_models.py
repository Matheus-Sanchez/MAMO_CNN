import os
import json
import math
import argparse
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import regularizers  # noqa: F401 (pode ser usado futuramente)

# Flags globais (configuradas via CLI)
DENSE_EXTENDED = False
DENSE_STATS = False

# ------------------------------------------------------------
# Utilidades
# ------------------------------------------------------------

def safe_int(x):
    try:
        return int(x)
    except Exception:
        return x


def extract_conv2d_flops(layer) -> Optional[int]:
    """Aproxima FLOPs para camada Conv2D: 2 * H * W * Cin * Cout * Kx * Ky.
    Ignora stride/padding e bias additions (relativamente pequenas).
    Retorna None se não puder calcular.
    """
    try:
        cfg = layer.get_config()
        kx, ky = cfg.get('kernel_size', [None, None])
        filters = cfg.get('filters')
        strides = cfg.get('strides', [1, 1])
        in_shape = layer.input_shape  # (None, H, W, Cin)
        out_shape = layer.output_shape  # (None, Hout, Wout, Cout)
        if any(s is None for s in [kx, ky, filters]):
            return None
        if not (isinstance(in_shape, tuple) and isinstance(out_shape, tuple)):
            return None
        _, Hout, Wout, Cout = out_shape
        Cin = in_shape[-1]
        if None in [Hout, Wout, Cin, Cout]:
            return None
        flops = 2 * Hout * Wout * Cin * Cout * kx * ky
        return int(flops)
    except Exception:
        return None


def extract_dense_flops(layer) -> Optional[int]:
    try:
        in_units = layer.input_shape[-1]
        out_units = layer.output_shape[-1]
        if None in [in_units, out_units]:
            return None
        return int(2 * in_units * out_units)
    except Exception:
        return None


FLOP_LAYER_FUNCS = {
    'Conv2D': extract_conv2d_flops,
    'Dense': extract_dense_flops,
}

# Padrões de diretórios de geração
GEN_NUM_RE = re.compile(r'^geracao_(\d+)$', re.IGNORECASE)

def discover_generation_dirs(outputs_dir: Path) -> List[Path]:
    found: Dict[str, Path] = {}
    for p in outputs_dir.iterdir():
        if p.is_dir() and GEN_NUM_RE.match(p.name):
            found[p.name] = p
    for p in outputs_dir.iterdir():
        if p.is_dir() and p.name.endswith('_geracao'):
            found.setdefault(p.name, p)
    numeric = []
    others = []
    for name, path in found.items():
        m = GEN_NUM_RE.match(name)
        if m:
            try:
                numeric.append((int(m.group(1)), name, path))
            except Exception:
                others.append((name, path))
        else:
            others.append((name, path))
    numeric.sort(key=lambda x: x[0])
    others.sort(key=lambda x: x[0])
    return [p for _, _, p in numeric] + [p for _, p in others]


def approximate_model_flops(model) -> int:
    total = 0
    for layer in model.layers:
        fn = FLOP_LAYER_FUNCS.get(layer.__class__.__name__)
        if fn:
            val = fn(layer)
            if val:
                total += val
    return total


def layer_summary(layer) -> Dict[str, Any]:
    cfg = {}
    try:
        cfg = layer.get_config() or {}
    except Exception:
        pass
    params = 0
    try:
        params = layer.count_params()
    except Exception:
        pass
    out_shape = None
    try:
        out_shape = layer.output_shape
    except Exception:
        pass
    extra: Dict[str, Any] = {}
    ln = layer.__class__.__name__
    if ln == 'Dense':
        extra['units'] = cfg.get('units')
        if DENSE_EXTENDED:
            # Inicializadores / regularizadores / constraints
            for k_src, k_dst in [
                ('kernel_initializer', 'kernel_initializer'),
                ('bias_initializer', 'bias_initializer'),
                ('kernel_constraint', 'kernel_constraint'),
                ('bias_constraint', 'bias_constraint')
            ]:
                val = cfg.get(k_src)
                if isinstance(val, dict):
                    extra[k_dst] = val.get('class_name')
                else:
                    extra[k_dst] = val
            # Regularizadores: extrai valores numéricos l1/l2 se possível
            for k_src, k_dst in [('kernel_regularizer', 'kernel_regularizer'), ('bias_regularizer', 'bias_regularizer')]:
                rval = cfg.get(k_src)
                if isinstance(rval, dict):
                    class_name = rval.get('class_name')
                    conf = rval.get('config', {})
                    out_r = {'type': class_name}
                    for kk in ['l1', 'l2']:
                        if kk in conf:
                            out_r[kk] = conf[kk]
                    extra[k_dst] = out_r
                elif rval is not None:
                    extra[k_dst] = str(rval)
            # Shapes e estatísticas de pesos
            try:
                w = layer.get_weights()
                if w:
                    kernel = w[0]
                    extra['kernel_shape'] = list(kernel.shape)
                    if DENSE_STATS:
                        extra['kernel_stats'] = {
                            'mean': float(np.mean(kernel)),
                            'std': float(np.std(kernel)),
                            'min': float(np.min(kernel)),
                            'max': float(np.max(kernel))
                        }
                    if len(w) > 1:
                        bias = w[1]
                        extra['bias_shape'] = list(bias.shape)
                        if DENSE_STATS:
                            extra['bias_stats'] = {
                                'mean': float(np.mean(bias)),
                                'std': float(np.std(bias)),
                                'min': float(np.min(bias)),
                                'max': float(np.max(bias))
                            }
            except Exception:
                pass
    if ln == 'Dropout':
        extra['rate'] = cfg.get('rate')
    if ln == 'Conv2D':
        extra['filters'] = cfg.get('filters')
        extra['kernel_size'] = cfg.get('kernel_size')
    return {
        'name': layer.name,
        'class_name': ln,
        'output_shape': out_shape,
        'params': params,
        'config_keys': list(cfg.keys())[:10],
        'activation': cfg.get('activation'),
        'trainable': getattr(layer, 'trainable', None),
        **extra
    }


def load_model_safely(path: Path):
    try:
        model = keras.models.load_model(path, compile=False)
        return model, None
    except Exception as e:
        return None, str(e)


# ------------------------------------------------------------
# Inferência de hiperparâmetros
# ------------------------------------------------------------

def infer_model_hyperparams(model) -> Dict[str, Any]:
    hp: Dict[str, Any] = {}
    try:
        ishape = getattr(model, 'input_shape', None)
        if isinstance(ishape, tuple) and len(ishape) == 4:
            _, h, w, c = ishape
            if h and w:
                hp['img_size'] = h if h == w else h
            if c is not None:
                hp['channels'] = c
        # num_classes
        if model.layers:
            last = model.layers[-1]
            if last.__class__.__name__ == 'Dense':
                try:
                    hp['num_classes'] = last.get_config().get('units')
                except Exception:
                    pass
        # conv_blocks: conta MaxPooling2D antes de GlobalAveragePooling2D/Flatten
        conv_blocks = 0
        for l in model.layers:
            if l.__class__.__name__ in ('GlobalAveragePooling2D', 'Flatten'):
                break
            if l.__class__.__name__ == 'MaxPooling2D':
                conv_blocks += 1
        if conv_blocks:
            hp['conv_blocks'] = conv_blocks
        # Primeiro Conv2D
        fconv = next((l for l in model.layers if l.__class__.__name__ == 'Conv2D'), None)
        if fconv:
            cfg = fconv.get_config()
            hp['filters_init'] = cfg.get('filters')
            ks = cfg.get('kernel_size')
            if ks:
                hp['kernel_size'] = ks[0] if isinstance(ks, (list, tuple)) else ks
            reg = getattr(fconv, 'kernel_regularizer', None)
            reg_val = None
            if reg is not None:
                reg_val = getattr(reg, 'l2', None)
                if reg_val is None:
                    try:
                        reg_cfg = reg.get_config()
                        reg_val = reg_cfg.get('l2') or reg_cfg.get('l1_l2')
                    except Exception:
                        pass
            if reg_val is not None:
                try:
                    hp['l2_reg'] = float(reg_val)
                except Exception:
                    pass
        # Pool size
        fpool = next((l for l in model.layers if l.__class__.__name__ == 'MaxPooling2D'), None)
        if fpool:
            try:
                ps = fpool.get_config().get('pool_size')
                if ps:
                    hp['pool_size'] = ps[0] if isinstance(ps, (list, tuple)) else ps
            except Exception:
                pass
        # Dropout rate
        fdrop = next((l for l in model.layers if l.__class__.__name__ == 'Dropout'), None)
        if fdrop:
            try:
                hp['dropout_rate'] = fdrop.get_config().get('rate')
            except Exception:
                pass
        # Dense (exclui última se classificação)
        dense_layers = [l for l in model.layers if l.__class__.__name__ == 'Dense']
        if dense_layers:
            if len(dense_layers) > 1:
                core = dense_layers[:-1]
                if core:
                    hp['dense_blocks'] = len(core)
                    try:
                        hp['dense_units'] = core[0].get_config().get('units')
                    except Exception:
                        pass
            else:
                try:
                    hp['dense_units'] = dense_layers[0].get_config().get('units')
                except Exception:
                    pass
    except Exception:
        pass
    return hp


# ------------------------------------------------------------
# Histórico / Métricas
# ------------------------------------------------------------

def parse_history_json(history_path: Path) -> Dict[str, Any]:
    try:
        with open(history_path, 'r') as f:
            data = json.load(f)
        metrics = {}
        for k, v in data.items():
            if isinstance(v, list) and v:
                metrics[f'final_{k}'] = float(v[-1])
                metrics[f'best_{k}'] = float(max(v)) if 'loss' not in k else float(min(v))
                metrics[f'epochs_{k}'] = len(v)
        # derivado comum
        if 'val_accuracy' in data:
            best_epoch = int(np.argmax(data['val_accuracy'])) + 1
            metrics['best_val_accuracy_epoch'] = best_epoch
        if 'val_loss' in data:
            best_val_loss_epoch = int(np.argmin(data['val_loss'])) + 1
            metrics['best_val_loss_epoch'] = best_val_loss_epoch
        metrics['history_file'] = str(history_path)
        return metrics
    except Exception as e:
        return {'history_file': str(history_path), 'error': str(e)}


def scan_history_files(folder: Path) -> List[Dict[str, Any]]:
    entries = []
    for hp in sorted(folder.glob('history_*.json')):
        entries.append(parse_history_json(hp))
    return entries


def extract_generation_name(path: Path) -> str:
    # Assume estrutura outputs/<geracao>
    return path.parent.name  # checkpoint path inside generation folder


# ------------------------------------------------------------
# Resultados agregados (results_*.json por geração)
# ------------------------------------------------------------

def parse_results_json(results_path: Path) -> Dict[str, Any]:
    try:
        with open(results_path, 'r') as f:
            data = json.load(f)
        out: Dict[str, Any] = {
            'results_file': str(results_path),
            'run_id': data.get('run_id')
        }
        # Hiperparâmetros principais
        hp = data.get('hyperparameters', {}) or {}
        out.update({
            'hp_lr': hp.get('lr'),
            'hp_batch_size': hp.get('batch_size'),
            'hp_epochs': hp.get('epochs'),
            'hp_conv_blocks': hp.get('conv_blocks'),
            'hp_dense_blocks': hp.get('dense_blocks'),
            'hp_dense_units': hp.get('dense_units'),
            'hp_dropout_rate': hp.get('dropout_rate'),
            'hp_l2_reg': hp.get('l2_reg'),
        })
        # Histórico dentro do results (se existir)
        th = data.get('training_history', {}) or {}
        if isinstance(th, dict):
            # Métricas desejadas: accuracy, loss, val_accuracy, val_loss
            for key, mode in [
                ('accuracy', 'max'),
                ('loss', 'min'),
                ('val_accuracy', 'max'),
                ('val_loss', 'min'),
            ]:
                seq = th.get(key)
                if isinstance(seq, list) and seq:
                    try:
                        out[f'results_final_{key}'] = float(seq[-1])
                    except Exception:
                        pass
                    try:
                        if mode == 'max':
                            best_val = max(seq)
                            best_epoch = int(np.argmax(seq)) + 1
                        else:
                            best_val = min(seq)
                            best_epoch = int(np.argmin(seq)) + 1
                        out[f'results_best_{key}'] = float(best_val)
                        out[f'results_best_{key}_epoch'] = best_epoch
                    except Exception:
                        pass
                    out[f'results_epochs_{key}'] = int(len(seq))
        # Métricas de avaliação
        evalm = data.get('evaluation_metrics', {}) or {}
        cr = evalm.get('classification_report', {}) or {}
        # Em alguns exports, 'accuracy' vem no nível do classification_report
        acc = cr.get('accuracy')
        if acc is not None:
            out['results_accuracy'] = float(acc)
        # Macro avg
        macro = cr.get('macro avg') or cr.get('macro_avg') or {}
        if isinstance(macro, dict) and macro:
            for k_src, k_dst in [
                ('precision', 'results_macro_precision'),
                ('recall', 'results_macro_recall'),
                ('f1-score', 'results_macro_f1'),
                ('support', 'results_macro_support'),
            ]:
                if k_src in macro:
                    out[k_dst] = float(macro[k_src]) if k_src != 'support' else int(macro[k_src])
        # Weighted avg
        weighted = cr.get('weighted avg') or cr.get('weighted_avg') or {}
        if isinstance(weighted, dict) and weighted:
            for k_src, k_dst in [
                ('precision', 'results_weighted_precision'),
                ('recall', 'results_weighted_recall'),
                ('f1-score', 'results_weighted_f1'),
                ('support', 'results_weighted_support'),
            ]:
                if k_src in weighted:
                    out[k_dst] = float(weighted[k_src]) if k_src != 'support' else int(weighted[k_src])
        # Métricas por classe individual (Normal, Benign, Malignant) se existirem
        for cls in ['Normal', 'Benign', 'Malignant']:
            cls_dict = cr.get(cls)
            if isinstance(cls_dict, dict):
                for k_src, k_dst in [
                    ('precision', f'results_cls_{cls.lower()}_precision'),
                    ('recall', f'results_cls_{cls.lower()}_recall'),
                    ('f1-score', f'results_cls_{cls.lower()}_f1'),
                    ('support', f'results_cls_{cls.lower()}_support'),
                ]:
                    if k_src in cls_dict:
                        val = cls_dict[k_src]
                        out[k_dst] = float(val) if k_src != 'support' else int(val)
        return out
    except Exception as e:
        return {'results_file': str(results_path), 'error': str(e)}


def scan_results_file(folder: Path) -> Dict[str, Any]:
    """Retorna o dict de métricas do arquivo results_*.json mais recente da pasta.
    Se não houver, retorna {}.
    """
    files = sorted(folder.glob('results_*.json'))
    if not files:
        return {}
    # Usa o último (ordem por nome já segue timestamp no padrão usado)
    return parse_results_json(files[-1])


# ------------------------------------------------------------
# Processo principal
# ------------------------------------------------------------

def analyze_models(outputs_dir: Path, include_flops: bool, limit_layers: Optional[int], tail_layers: int = 0) -> Dict[str, Any]:
    results = []
    for gen_dir in discover_generation_dirs(outputs_dir):
        # Histories para esta geração
        histories = scan_history_files(gen_dir)
        # Results agregados desta geração
        results_info = scan_results_file(gen_dir)
        # Mapear checkpoints
        for ckpt in sorted(gen_dir.glob('cnn_checkpoint_ep*.h5')) + sorted(gen_dir.glob('cnn_checkpoint_ep*.keras')):
            model_info: Dict[str, Any] = {
                'generation': gen_dir.name,
                'checkpoint_file': str(ckpt),
            }
            model, err = load_model_safely(ckpt)
            if model is None:
                model_info['load_error'] = err
                if results_info:
                    model_info['results'] = results_info
                model_info['histories'] = histories
                results.append(model_info)
                continue
            # Parâmetros
            try:
                total_params = model.count_params()
                trainable_params = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
                non_trainable_params = int(np.sum([np.prod(w.shape) for w in model.non_trainable_weights]))
            except Exception:
                total_params = trainable_params = non_trainable_params = None
            model_info.update({
                'num_layers': len(model.layers),
                'input_shape': getattr(model, 'input_shape', None),
                'output_shape': getattr(model, 'output_shape', None),
                'total_params': total_params,
                'trainable_params': trainable_params,
                'non_trainable_params': non_trainable_params,
            })
            model_info['inferred_hp'] = infer_model_hyperparams(model)
            # FLOPs
            if include_flops:
                try:
                    model_info['approx_flops'] = approximate_model_flops(model)
                except Exception as e:
                    model_info['approx_flops_error'] = str(e)
            # Layers detalhados
            # Coleta de camadas com suporte a tail_layers para garantir Dense finais
            all_layers = model.layers
            if limit_layers and len(all_layers) > limit_layers:
                tail = tail_layers if tail_layers > 0 else 0
                head_count = max(limit_layers - tail, 0)
                head_part = all_layers[:head_count]
                tail_part = all_layers[-tail:] if tail > 0 else []
                # Evita duplicação se overlap
                combined = head_part + [l for l in tail_part if l not in head_part]
                layer_details = [layer_summary(l) for l in combined]
                model_info['layer_details'] = layer_details
                model_info['layer_details_truncated'] = True
            else:
                model_info['layer_details'] = [layer_summary(l) for l in all_layers]
            # Associar melhor histórico disponível (último ou único)
            model_info['histories'] = histories
            if results_info:
                model_info['results'] = results_info
            results.append(model_info)
    # Cria visão tabular resumida
    flat_rows = []
    for r in results:
        hist_best_val_acc = None
        hist_epochs = None
        if r.get('histories'):
            # pega o history com melhor val_accuracy
            best = None
            for h in r['histories']:
                va = h.get('best_val_accuracy')
                if va is not None:
                    if best is None or va > best.get('best_val_accuracy', -1):
                        best = h
            if best:
                hist_best_val_acc = best.get('best_val_accuracy')
                hist_epochs = best.get('epochs_val_accuracy')
        res = r.get('results') or {}
        base_row = {
            'generation': r.get('generation'),
            'checkpoint': Path(r.get('checkpoint_file')).name,
            'total_params': r.get('total_params'),
            'approx_flops': r.get('approx_flops'),
            'layers': r.get('num_layers'),
            'best_val_accuracy': hist_best_val_acc,
            'epochs': hist_epochs,
        }
        # Adiciona dinamicamente todas as chaves results_*
        for k, v in res.items():
            if k.startswith('results_') or k.startswith('hp_'):
                base_row[k] = v
        flat_rows.append(base_row)
    table_df = pd.DataFrame(flat_rows)
    return {'models': results, 'summary_table': table_df}


# ------------------------------------------------------------
# Diff (comparação entre gerações)
# ------------------------------------------------------------

import re

EPOCH_RE = re.compile(r'ep(\d+)', re.IGNORECASE)


def extract_epoch(checkpoint_path: str) -> Optional[int]:
    m = EPOCH_RE.search(Path(checkpoint_path).name)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None


def best_history_metrics(hist_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not hist_list:
        return {}
    # Escolhe o history com maior best_val_accuracy se disponível
    selected = None
    for h in hist_list:
        va = h.get('best_val_accuracy')
        if va is not None:
            if selected is None or va > selected.get('best_val_accuracy', -1):
                selected = h
    if selected is None:
        selected = hist_list[0]
    # Filtra apenas chaves de métricas
    keep = {k: v for k, v in selected.items() if k.startswith(('final_', 'best_', 'epochs_', 'best_val_', 'history_file', 'final_val_', 'best_val_loss'))}
    return keep


def layer_dict_by_name(model_info: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    layers = model_info.get('layer_details') or []
    out = {}
    for ld in layers:
        nm = ld.get('name')
        if nm:
            out[nm] = ld
    return out


def diff_layers(base_layers: Dict[str, Dict[str, Any]], cur_layers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    base_names = set(base_layers.keys())
    cur_names = set(cur_layers.keys())
    added = sorted(list(cur_names - base_names))
    removed = sorted(list(base_names - cur_names))
    changed = []
    intersect = base_names & cur_names
    tracked_fields = ['params', 'activation', 'class_name', 'units', 'filters', 'kernel_size']
    for name in sorted(intersect):
        b = base_layers[name]
        c = cur_layers[name]
        field_changes = {}
        for field in tracked_fields:
            if b.get(field) != c.get(field):
                field_changes[field] = {
                    'baseline': b.get(field),
                    'current': c.get(field)
                }
        if field_changes:
            changed.append({'name': name, 'changes': field_changes})
    return {
        'added_layers': added if added else None,
        'removed_layers': removed if removed else None,
        'changed_layers': changed if changed else None
    }


def diff_numeric_field(base: Dict[str, Any], cur: Dict[str, Any], field: str) -> Optional[Dict[str, Any]]:
    if field not in base or field not in cur:
        return None
    b = base.get(field)
    c = cur.get(field)
    if b == c:
        return None
    try:
        delta = c - b
        delta_pct = (delta / b * 100.0) if b else None
    except Exception:
        delta = None
        delta_pct = None
    return {
        'baseline': b,
        'current': c,
        'delta': delta,
        'delta_pct': round(delta_pct, 4) if delta_pct is not None else None
    }


def build_generation_index(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    idx: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        gen = r.get('generation')
        if not gen:
            continue
        idx.setdefault(gen, []).append(r)
    # ordena por epoch se disponível
    for gen, lst in idx.items():
        lst.sort(key=lambda x: (extract_epoch(x.get('checkpoint_file', '')) or 0))
    return idx


def generate_diff_structure(results: List[Dict[str, Any]], baseline_generation: str) -> Dict[str, Any]:
    idx = build_generation_index(results)
    if baseline_generation not in idx:
        return {
            'error': f'Baseline generation "{baseline_generation}" não encontrada.',
            'available_generations': sorted(idx.keys())
        }
    baseline_models = idx[baseline_generation]
    baseline_by_epoch = {extract_epoch(m.get('checkpoint_file','')): m for m in baseline_models}
    diff_out = {
        'baseline_generation': baseline_generation,
        'baseline_full': baseline_models,  # inclui tudo
        'comparisons': {}
    }
    for gen, models in idx.items():
        if gen == baseline_generation:
            continue
        gen_diffs = []
        for m in models:
            cur_epoch = extract_epoch(m.get('checkpoint_file',''))
            base = baseline_by_epoch.get(cur_epoch)
            if base is None:
                # fallback: usa o primeiro baseline
                base = baseline_models[0]
            model_diff = {
                'generation': gen,
                'checkpoint_file': m.get('checkpoint_file'),
                'epoch': cur_epoch,
                'baseline_checkpoint': base.get('checkpoint_file'),
                'metrics': best_history_metrics(m.get('histories') or []),
                'diff': {}
            }
            # Se o modelo atual não carregou
            if m.get('load_error'):
                model_diff['status'] = 'unreadable_checkpoint'
                model_diff['load_error'] = m.get('load_error')
                model_diff['diff'] = {'note': 'Checkpoint não pôde ser carregado; sem comparação estrutural.'}
                gen_diffs.append(model_diff)
                continue
            if base.get('load_error'):
                model_diff['diff']['baseline_note'] = 'Baseline selecionado está inválido para este epoch.'
            for field in ['total_params', 'trainable_params', 'non_trainable_params', 'num_layers', 'approx_flops']:
                dn = diff_numeric_field(base, m, field)
                if dn:
                    model_diff['diff'][field] = dn
            # Hiperparâmetros inferidos
            hp_base = base.get('inferred_hp') or {}
            hp_cur = m.get('inferred_hp') or {}
            hp_changes = {}
            for k in sorted(set(hp_base.keys()) | set(hp_cur.keys())):
                vb = hp_base.get(k)
                vc = hp_cur.get(k)
                if vb != vc:
                    hp_changes[k] = {'baseline': vb, 'current': vc}
            if hp_changes:
                model_diff['diff']['hyperparameters'] = hp_changes
            # Diferença de layers (mostra somente se houver mudanças)
            layer_diff = diff_layers(layer_dict_by_name(base), layer_dict_by_name(m))
            if any(layer_diff.values()):
                model_diff['diff']['layers'] = {k: v for k, v in layer_diff.items() if v}
            # Se não houve nenhuma diferença estrutural, marca
            if not model_diff['diff']:
                model_diff['diff'] = {'note': 'Sem mudanças detectadas em campos analisados.'}
            gen_diffs.append(model_diff)
        diff_out['comparisons'][gen] = gen_diffs
    return diff_out


def save_outputs(analysis: Dict[str, Any], out_json: Path, out_csv: Path, csv_sep: str = ','):
    # JSON completo
    serializable = {'models': analysis['models']}
    with open(out_json, 'w') as f:
        json.dump(serializable, f, indent=2, default=str)
    # CSV resumo
    if not analysis['summary_table'].empty:
        df = analysis['summary_table']
        # Define ordem preferida de prefixos
        preferred = [
            'generation', 'checkpoint', 'total_params', 'approx_flops', 'layers', 'best_val_accuracy', 'epochs',
            # training history extracted from results
            'results_final_accuracy','results_best_accuracy','results_best_accuracy_epoch','results_epochs_accuracy',
            'results_final_loss','results_best_loss','results_best_loss_epoch','results_epochs_loss',
            'results_final_val_accuracy','results_best_val_accuracy','results_best_val_accuracy_epoch','results_epochs_val_accuracy',
            'results_final_val_loss','results_best_val_loss','results_best_val_loss_epoch','results_epochs_val_loss',
            # class metrics
            'results_cls_normal_precision','results_cls_normal_recall','results_cls_normal_f1','results_cls_normal_support',
            'results_cls_benign_precision','results_cls_benign_recall','results_cls_benign_f1','results_cls_benign_support',
            'results_cls_malignant_precision','results_cls_malignant_recall','results_cls_malignant_f1','results_cls_malignant_support',
            # macro / weighted
            'results_accuracy','results_macro_precision','results_macro_recall','results_macro_f1','results_macro_support',
            'results_weighted_precision','results_weighted_recall','results_weighted_f1','results_weighted_support',
            # hp
            'hp_lr','hp_batch_size','hp_epochs','hp_conv_blocks','hp_dense_blocks','hp_dense_units','hp_dropout_rate','hp_l2_reg'
        ]
        ordered = [c for c in preferred if c in df.columns]
        # Add any remaining columns at end
        remaining = [c for c in df.columns if c not in ordered]
        df = df[ordered + remaining]
        df.to_csv(out_csv, index=False, sep=csv_sep)


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Extrai detalhes de modelos Keras/TensorFlow para comparação.')
    parser.add_argument('--outputs-dir', type=str, default='outputs', help='Diretório raiz onde estão as pastas *geracao_')
    parser.add_argument('--include-flops', action='store_true', default=True, help='Calcula FLOPs aproximados (Conv2D, Dense). Ativo por padrão.')
    parser.add_argument('--limit-layers', type=int, default=0, help='Limita número de camadas detalhadas (0 = todas).')
    parser.add_argument('--json', type=str, default=None, help='Arquivo JSON de saída (detalhado).')
    parser.add_argument('--csv', type=str, default=None, help='Arquivo CSV de saída (resumo).')
    parser.add_argument('--diff-baseline-generation', type=str, default=None, help='Se fornecido, gera JSON de diferenças usando esta geração como baseline (ex: primeira_geracao).')
    parser.add_argument('--diff-json', type=str, default=None, help='Arquivo JSON de saída para diferenças (se não passado, gera em outputs/ diff_<timestamp>.json).')
    parser.add_argument('--compact-layers', action='store_true', help='Remove layer_details repetidos para reduzir tamanho do JSON.')
    parser.add_argument('--dense-details', action='store_true', help='Inclui detalhes estendidos de camadas Dense (inicializadores, regularizadores, shapes).')
    parser.add_argument('--dense-stats', action='store_true', help='Inclui estatísticas (mean/std/min/max) dos pesos/bias das Dense. Requer --dense-details.')
    parser.add_argument('--tail-layers', type=int, default=0, help='Número de camadas finais a preservar mesmo com truncamento (garante ver Dense finais).')
    parser.add_argument('--csv-sep', type=str, default=';', help='Separador de colunas do CSV (padrão ; para compatibilidade com Excel em pt-BR).')

    args = parser.parse_args()
    outputs_dir = Path(args.outputs_dir).resolve()
    if not outputs_dir.exists():
        raise SystemExit(f'Diretório não encontrado: {outputs_dir}')

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_json = Path(args.json) if args.json else outputs_dir / f'analysis_{ts}.json'
    out_csv = Path(args.csv) if args.csv else outputs_dir / f'analysis_{ts}.csv'

    global DENSE_EXTENDED, DENSE_STATS
    DENSE_EXTENDED = args.dense_details
    DENSE_STATS = args.dense_stats and args.dense_details

    analysis = analyze_models(outputs_dir, include_flops=args.include_flops, limit_layers=args.limit_layers or None, tail_layers=args.tail_layers)

    if args.compact_layers:
        seen_signatures: Dict[Tuple[int, int], bool] = {}
        for m in analysis['models']:
            if m.get('load_error'):
                continue
            sig = (m.get('total_params'), m.get('num_layers'))
            if sig in seen_signatures:
                if 'layer_details' in m:
                    del m['layer_details']
                    m['layer_details_omitted'] = 'duplicate_signature'
            else:
                seen_signatures[sig] = True

    save_outputs(analysis, out_json, out_csv, csv_sep=args.csv_sep)

    print('\nResumo (primeiras linhas):')
    if analysis['summary_table'].empty:
        print('Nenhum modelo encontrado.')
    else:
        print(analysis['summary_table'].head().to_string(index=False))
    print(f'\n✅ Arquivo JSON detalhado: {out_json}')
    print(f'✅ Arquivo CSV resumo   : {out_csv}')
    if args.include_flops:
        print('ℹ️  FLOPs são aproximados e consideram apenas Conv2D e Dense.')

    # Gera diff se solicitado
    if args.diff_baseline_generation:
        diff_struct = generate_diff_structure(analysis['models'], args.diff_baseline_generation)
        diff_json_path = Path(args.diff_json) if args.diff_json else outputs_dir / f'diff_{args.diff_baseline_generation}_{ts}.json'
        with open(diff_json_path, 'w') as f:
            json.dump(diff_struct, f, indent=2, default=str)
        if 'error' in diff_struct:
            print(f'⚠️  Diferenças não geradas: {diff_struct["error"]}')
        else:
            print(f'✅ Arquivo de diferenças gerado: {diff_json_path}')


if __name__ == '__main__':
    main()
