# Apollo Studio experimental (desktop)

Protótipo local e prático, separado do modelo Apollo ainda não treinado e da interface web Worker.

## Requisitos

- Python 3.10 ou mais recente.
- FFmpeg instalado e no PATH para renderizar o anúncio MP4. Sem FFmpeg, o jogo e a capa ainda são produzidos, mas o vídeo informa explicitamente que a ferramenta está ausente.
- Navegador desktop atual com WebGL habilitado (Chrome, Edge ou Firefox).

O Studio usa apenas a biblioteca padrão do Python e ferramentas locais. Não exige PyTorch, npm install, chave de API, pesos pré-treinados, modelo remoto, conta ou serviço pago.

## Iniciar

Na raiz do repositório, execute:

    python -m experimental.studio_server

O servidor escuta apenas em 127.0.0.1:8765 e abre o navegador. Se ele não abrir sozinho, acesse http://127.0.0.1:8765/.

Para não abrir o navegador automaticamente:

    python -m experimental.studio_server --no-browser

Pressione Ctrl+C no terminal para encerrar. Os resultados ficam em experimental/outputs/. O ZIP inclui jogo, capa SVG, vídeo MP4 quando FFmpeg está disponível e README de proveniência.

## Fazer o teste Flappy

O formulário inicia com o pedido Flappy. Edite o texto e clique em Gerar. Para personalizar:

- Escreva Título: Nome do jogo para mudar o nome.
- Use espaço/neon, floresta ou oceano para escolher uma paleta.
- Use difícil/rápido para aumentar a velocidade dos obstáculos.

O jogo abre no navegador. Controles: Espaço, seta para cima, W, clique ou toque.

## O que realmente produz cada artefato

| Saída | Mecanismo | Modelo Apollo usado? |
|---|---|---|
| Jogo | Template paramétrico WebGL com física, obstáculos, pontuação e controles | Não |
| Capa | SVG vetorial gerado por formas e regras locais | Não |
| Vídeo | Quadros PPM renderizados localmente e codificados com FFmpeg | Não |
| Chat/modelo Apollo | Ainda não conectado; nenhum checkpoint treinado é presumido | Não |

Isto ainda não são três agentes de IA funcionais. É um pipeline de ferramentas locais que cria arquivos reais. O pequeno checkpoint sintético da CI não é tratado como modelo criativo treinado e não é utilizado.

## Limitações

- O jogo é um protótipo arcade 3D simples, não um jogo comercial completo. A geometria é básica e usa WebGL direto.
- Tema e dificuldade são escolhidos por palavras-chave; a lógica do jogo é um template paramétrico, não geração de código livre por um modelo.
- A capa é arte vetorial por regras, não um modelo de imagem.
- O vídeo é uma animação promocional renderizada localmente, não captura real da jogabilidade nem geração por IA.
- O Studio não chama o checkpoint Apollo. Conectar um modelo de programação, imagem ou vídeo só será correto depois de treinar e avaliar esses modelos de forma independente.
- O Studio não executa código arbitrário enviado por usuário/modelo; só gera e serve arquivos de seu próprio template local.
