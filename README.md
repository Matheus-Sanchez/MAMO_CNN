# MAMO_CNN — Guia de inicialização (WSL + GPU RTX)

Este guia mostra como preparar o ambiente no Windows com WSL2 (Ubuntu), habilitar GPU NVIDIA, instalar dependências e executar o projeto.

Se preferir, há um comando único no PowerShell chamando o WSL — veja a seção “Executar a partir do PowerShell (opcional)”.

---

## Pré-requisitos
- Windows 11 com WSL2 (Ubuntu) instalado
- GPU NVIDIA (ex.: RTX A2000) com driver recente no Windows (NVIDIA-SMI funcionando)
- A pasta do projeto (este repositório) está em: `C:\Users\matheus.sduda\source\repos\mamo_cnn`
- Dataset Mammo-Bench disponível em: `C:\Users\matheus.sduda\source\repos\mamo_cnn\dataset\Mammo_Data\Mammo-Bench` (ajuste se necessário)

Dica: O WSL monta o drive C: em `/mnt/c`. Assim, o caminho acima vira:
`/mnt/c/Users/matheus.sduda/source/repos/mamo_cnn/dataset/Mammo_Data/Mammo-Bench` dentro do Ubuntu.

---

## Passo a passo (no WSL/Ubuntu)
Abra o app “Ubuntu” (WSL) e rode os comandos abaixo.

```bash
# 0) Atualize WSL e instale Ubuntu (se ainda não fez) — rode no PowerShell com admin:
# wsl --update
# wsl --install -d Ubuntu
# Reinicie se solicitado e abra o app Ubuntu.

wsl -d Ubuntu
wsl -l -v
wsl --status
# 1) Atualize pacotes e instale utilitários
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential wget curl ca-certificates python3-venv python3-pip

# 2) Crie e ative um ambiente virtual do Python
python3 -m venv ~/tf-venv
source ~/tf-venv/bin/activate

# 3) Atualize pip e instale TensorFlow com CUDA para WSL (CUDA 12.x)
python -m pip install --upgrade pip setuptools wheel
pip install "tensorflow[and-cuda]"  # Ex.: 2.20.0

# 4) Dependências do projeto
pip install pandas scikit-learn matplotlib
# (opcional) se for usar OpenCV em outros scripts
# pip install opencv-python
# sudo apt-get install -y libgl1 libglib2.0-0

# 5) Verifique GPU no WSL
nvidia-smi
python -c "import tensorflow as tf; print('TF', tf.__version__, tf.config.list_physical_devices('GPU'))"

# 6) Teste rápido do TF + GPU (arquivo do repo)
cd /mnt/c/Users/matheus.sduda/source/repos/mamo_cnn
python teste_gpu.py

# 7) Configure o dataset e rode um smoke test do treino
export MAMMO_PATH="/mnt/c/Users/matheus.sduda/source/repos/mamo_cnn/dataset/Mammo_Data/Mammo-Bench"
# Overrides para teste rápido (adicionados no main.py)
export EPOCHS=1
export BATCH_SIZE=2
export IMG_SIZE=256

python main.py
```

Se tudo estiver certo, o TensorFlow listará a GPU e o treino rodará uma época com batch pequeno. Os resultados/saves vão para `outputs/primeira_geracao` (por padrão).

---

## Reativar o ambiente após reinício/desligamento
Se a máquina foi reiniciada/desligada, reative o venv do WSL e repita os testes:

No Ubuntu (WSL):
```bash
source ~/tf-venv/bin/activate
cd /mnt/c/Users/matheus.sduda/source/repos/mamo_cnn
nvidia-smi
python -c "import tensorflow as tf; print('TF', tf.__version__, tf.config.list_physical_devices('GPU'))"
python teste_gpu.py

# (opcional) Smoke test do treino
export MAMMO_PATH="/mnt/c/Users/matheus.sduda/source/repos/mamo_cnn/dataset/Mammo_Data/Mammo-Bench"
export EPOCHS=1 BATCH_SIZE=2 IMG_SIZE=256
python main.py
```

Pelo PowerShell (chamando o WSL em uma linha):
```powershell
wsl -e bash -lc "source ~/tf-venv/bin/activate; cd /mnt/c/Users/matheus.sduda/source/repos/mamo_cnn; nvidia-smi; python -c 'import tensorflow as tf; print(\'TF\', tf.__version__, tf.config.list_physical_devices(\'GPU\'))'; python teste_gpu.py"
```

Se o WSL não iniciar corretamente:
```powershell
# Ver status e distros
wsl -l -v
wsl --status

# Reiniciar backend do WSL
wsl --shutdown
net stop LxssManager; net start LxssManager

# Abrir Ubuntu novamente
wsl -d Ubuntu
```

Importante: Evite usar o venv do Windows (`tfenv`) para GPU. Use sempre o venv Linux do WSL (`~/tf-venv`).

---

## Abrir o Ubuntu (WSL) a partir do Windows
- Pelo menu Iniciar: procure por “Ubuntu” e abra o app.
- Pelo PowerShell (abre uma sessão interativa do Ubuntu):

```powershell
wsl -d Ubuntu
```

- Listar e verificar distros (PowerShell):

```powershell
wsl -l -v
wsl --status
```

- Se ainda não tiver Ubuntu instalado (PowerShell como Admin):

```powershell
wsl --install -d Ubuntu
```

- Rodar um único comando dentro do Ubuntu sem abrir janela (PowerShell):

```powershell
wsl -e bash -lc "source ~/tf-venv/bin/activate; python -c 'import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices(\"GPU\"))'"
```

---

## Executar a partir do PowerShell (opcional)
Sem abrir o Ubuntu manualmente, você pode chamar o WSL por uma única linha no PowerShell. No diretório do projeto:

```powershell
wsl -e bash -lc "source ~/tf-venv/bin/activate; pip install -U pip pandas scikit-learn matplotlib; export MAMMO_PATH='/mnt/c/Users/matheus.sduda/source/repos/mamo_cnn/dataset/Mammo_Data/Mammo-Bench'; export EPOCHS=1; export BATCH_SIZE=2; export IMG_SIZE=256; cd /mnt/c/Users/matheus.sduda/source/repos/mamo_cnn; python teste_gpu.py; python main.py"
```

Observação: O comando `source` é do bash (Linux). Não use `source` diretamente no PowerShell — sempre invoque o bash via `wsl -e bash -lc`.

---

## Desativar o venv do Windows (`tfenv`)
Se você ativou o venv do Windows por engano e quer sair dele, no PowerShell onde ele está ativo execute:

```powershell
deactivate
```

Verificar se há um venv ativo (mostra vazio se não houver):

```powershell
echo $env:VIRTUAL_ENV
```

Opcional (se quiser evitar uso acidental do `tfenv` para GPU): simplesmente não o ative. Para remover o venv Windows por completo (cuidado, apaga a pasta), no diretório do projeto:

```powershell
Remove-Item -Recurse -Force .\tfenv
```

Lembrete: para treinar com GPU, use sempre o venv do WSL: `wsl -e bash -lc "source ~/tf-venv/bin/activate; ..."`.

---

## Variáveis de ambiente suportadas (no main.py)
- `MAMMO_PATH`: caminho absoluto da pasta `Mammo-Bench` (contém CSV_Files, Masks, Preprocessed_Dataset)
- `EPOCHS`: substitui `HP["epochs"]`
- `BATCH_SIZE`: substitui `HP["batch_size"]`
- `IMG_SIZE`: substitui `HP["img_size"]`

Exemplo:
```bash
export MAMMO_PATH="/mnt/c/Users/matheus.sduda/source/repos/mamo_cnn/dataset/Mammo_Data/Mammo-Bench"
export EPOCHS=1 BATCH_SIZE=2 IMG_SIZE=256
python main.py
```

---

## Estrutura esperada do dataset
```
Mammo-Bench/
├─ CSV_Files/
│  └─ mammo-bench_nbm_classification.csv
├─ Preprocessed_Dataset/
├─ Masks/
└─ ...
```
Se o CSV não for encontrado, confira o caminho e a variável `MAMMO_PATH`.

---

## Dicas de performance
- Evite treinar diretamente em `/mnt/c/...` (acesso a disco pode ser mais lento). Para maior velocidade, copie o dataset para o filesystem do WSL, por exemplo `/home/<usuario>/datasets/Mammo-Bench`, e ajuste `MAMMO_PATH`.
- Ativamos o alocador `TF_GPU_ALLOCATOR=cuda_malloc_async` no código para melhorar a fragmentação de memória.

---

## Solução de problemas
- “Command 'python' not found” no WSL
  - Você não precisa reinstalar pacotes a cada sessão. Eles ficam salvos no venv. Basta reativar: `source ~/tf-venv/bin/activate` e então use `python ...`.
  - Se preferir sem venv, use `python3 ...` (mas aí os pacotes não estarão instalados globalmente).
  - Opcional: `sudo apt install -y python-is-python3` cria o alias `python -> python3`. Recomendação: mantenha o uso do venv.
- “ModuleNotFoundError: No module named 'pandas'”
  - Instale dependências dentro do venv do WSL: `source ~/tf-venv/bin/activate && pip install pandas scikit-learn matplotlib`
- “CSV não encontrado”
  - Garanta que `MAMMO_PATH` aponta para a pasta `Mammo-Bench` correta.
- “Nenhuma GPU detectada” no WSL
  - Verifique `nvidia-smi` dentro do WSL. Atualize o driver no Windows. Certifique-se que está usando WSL2 (veja `wsl -l -v` no PowerShell).
- “source: command not found” no PowerShell
  - `source` é do bash. Use `wsl -e bash -lc "source ..."` ou abra o app Ubuntu.
- “Fatal error in launcher” do `pip.exe` no Windows
  - O venv do Windows aponta para um Python movido/antigo. Para GPU, ignore o venv do Windows e use o venv do WSL (`~/tf-venv`). Se quiser reparar no Windows: apague `tfenv` e recrie — mas para GPU mantenha o fluxo via WSL.

---

## Alternativas (opcional)
- Conda no WSL: criar env `conda create -n tf python=3.12 -y` e instalar `pip install "tensorflow[and-cuda]" pandas scikit-learn matplotlib`.
- Windows nativo (avançado): usar TensorFlow 2.10 com CUDA 11.x + cuDNN 8.x. Requer instalar CUDA Toolkit 11.8, copiar cuDNN para `C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.8`, ajustar PATH, etc.

---

## Onde ficam os outputs
Por padrão, artefatos (checkpoints, TFLite, histórico) ficam em `outputs/primeira_geracao`. Você pode alterar a variável `EXPERIMENTO` no `main.py` para organizar novas execuções.

---

## Comandos úteis
```bash
# Ativar venv (WSL)
source ~/tf-venv/bin/activate

# Atualizar TF para versão específica
pip install --upgrade "tensorflow[and-cuda]==2.20.0"

# Checar build CUDA/cuDNN do TF
python - <<'PY'
import tensorflow as tf
print('TF:', tf.__version__)
print('CUDA build:', tf.sysconfig.get_build_info().get('cuda_version'))
print('cuDNN build:', tf.sysconfig.get_build_info().get('cudnn_version'))
print('GPUs:', tf.config.list_physical_devices('GPU'))
PY
```

---

Pronto! Se precisar, posso adaptar o README para um fluxo com Conda ou com Windows nativo (CUDA 11.x).
