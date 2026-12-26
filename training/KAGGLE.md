# Treinar e testar no Kaggle sem custos

O notebook principal é Apollo_Kaggle_Zero_Cost.ipynb. Ele é autocontido, não baixa pacotes nem pesos e não chama APIs de inferência.

## Primeiro smoke test
1. No Kaggle, crie/import um Notebook a partir do arquivo .ipynb.
2. Em Settings → Accelerator, escolha GPU gratuita se aparecer. Se não aparecer, deixe CPU.
3. Mantenha DATA_ROOT = None e execute todas as células.
4. Confira device, parâmetros, tempo, RAM/VRAM, checkpoint, loss e perplexity. O modo padrão usa snippets sintéticos próprios; isso só testa o pipeline.

O notebook usa teto de 6 horas por execução e checkpoint periódico; o valor não amplia limites do Kaggle. A documentação principal informa até 12h por sessão CPU/GPU e 20GB de saída; a página de dicas de GPU cita 30h semanais e sessões até 9h. Como podem variar por conta/época, confira a quota efetiva no editor e não inicie se não houver quota gratuita.

## Salvar/retomar
- Salve uma versão do Notebook e habilite a gravação de arquivos de saída.
- Confirme que apollo_checkpoint/checkpoint.pt e tokenizer.json aparecem em Output.
- Em nova sessão, use Input → Add Input → Notebook Output e anexe a saída da versão anterior.
- O notebook encontra um único checkpoint automaticamente. Com vários, informe RESUME_FROM com o caminho de checkpoint.pt.
- A retomada confere hashes dos dois splits e configuração do modelo. Se mudar dados, contexto, largura, camadas ou cabeças, não force a retomada.

A saída de uma versão de notebook pode ser anexada como Input conforme a documentação Kaggle: https://www.kaggle.com/docs/notebooks

## Dataset real
Para treinar em código real, anexe um Dataset próprio com diretórios corpus/ e validation/, ambos com manifest.jsonl completo. Use somente licença permitida e revisada; cada projeto/source_id deve estar em um split. Defina DATA_ROOT = Path("/kaggle/input/NOME-DO-DATASET"). O notebook não busca nem baixa conteúdo.

## Orçamento
Use só a GPU gratuita disponível ou CPU. Nunca escolha opções pagas, não contrate instância e não configure serviço externo. Não mantenha sessão aberta sem necessidade; a quota GPU gratuita é limitada. Um modelo de 10B não é meta executável no Kaggle gratuito deste notebook.
