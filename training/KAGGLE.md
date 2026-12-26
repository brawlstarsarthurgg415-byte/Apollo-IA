# Treinar e testar no Kaggle sem custos

O notebook principal é Apollo_Kaggle_Zero_Cost.ipynb. Ele é autocontido, não baixa pacotes nem pesos e não chama APIs de inferência.

## Primeiro smoke test
1. No Kaggle, crie/import um Notebook a partir do arquivo .ipynb.
2. Em Settings → Accelerator, escolha GPU gratuita se aparecer. Se não aparecer, deixe CPU.
3. Mantenha DATA_ROOT = None e execute todas as células.
4. Confira device, parâmetros, tempo, RAM/VRAM, checkpoint, loss e perplexity. O modo padrão usa snippets sintéticos próprios; isso só testa o pipeline.

O notebook aceita `APOLLO_GPU_MODE=auto`, `one` ou `two` (default `auto`) e `APOLLO_GPU_INDEX=0`, `1` etc. (default `0`). O índice define a GPU principal. Por exemplo, `APOLLO_GPU_MODE=one` + `APOLLO_GPU_INDEX=1` usa somente a GPU 1; `APOLLO_GPU_MODE=two` + `APOLLO_GPU_INDEX=1` usa `device_ids=[1, 0]` quando as duas placas estão disponíveis e o batch pode ser dividido. O notebook imprime os nomes e índices detectados e em uso. Duas GPUs não somam VRAM; DataParallel divide o batch. Se só uma GPU estiver disponível, `two` avisa e usa essa GPU; se o índice escolhido não existir, o fallback é CPU, sem trocar silenciosamente para outra placa. O notebook usa teto de 6 horas por execução e checkpoint periódico; o valor não amplia limites do Kaggle. A documentação principal informa até 12h por sessão CPU/GPU e 20GB de saída; a página de dicas de GPU cita 30h semanais e sessões até 9h. Como podem variar por conta/época, confira a quota efetiva no editor e não inicie se não houver quota gratuita.

## Salvar/retomar
- Salve uma versão do Notebook e habilite a gravação de arquivos de saída.
- Confirme que apollo_checkpoint/checkpoint.pt e tokenizer.json aparecem em Output.
- Em nova sessão, use Input → Add Input → Notebook Output e anexe a saída da versão anterior.
- O notebook encontra um único checkpoint automaticamente. Com vários, informe RESUME_FROM com o caminho de checkpoint.pt.
- A retomada confere SHA-256 dos bytes originais dos dois splits e configuração do modelo; também restaura os estados completos do AdamW (contador de passo e momentos), além do RNG. Se mudar dados, contexto, largura, camadas ou cabeças, não force a retomada.

A saída de uma versão de notebook pode ser anexada como Input conforme a documentação Kaggle: https://www.kaggle.com/docs/notebooks

## Dataset real
Para treinar em código real, anexe um Dataset próprio com diretórios corpus/ e validation/, ambos com manifest.jsonl completo. Use somente licença permitida e revisada; cada projeto/source_id deve estar em um split. Defina DATA_ROOT = Path("/kaggle/input/NOME-DO-DATASET"). O notebook não busca nem baixa conteúdo. O modo `two` só é usado se duas GPUs estiverem realmente disponíveis; o nome/modelo de GPU varia por sessão e não há promessa de P100 ou outro acelerador fixo. O checkpoint verifica espaço livre antes e depois de serializar, preserva o arquivo anterior e mantém uma reserva de disco.

## Orçamento
Use só a GPU gratuita disponível ou CPU. Nunca escolha opções pagas, não contrate instância e não configure serviço externo. Não mantenha sessão aberta sem necessidade; a quota GPU gratuita é limitada. Um modelo de 10B não é meta executável no Kaggle gratuito deste notebook.
