# Planejamento inicial — Apollo IA

> Este documento é uma proposta. A Apollo IA ainda está em fase inicial: modelo, treinamento e funcionalidades não estão implementados.

## Visão
Criar uma assistente especializada em programação, capaz de ajudar a escrever, explicar, revisar e corrigir código.

## Primeira versão proposta
- Interface de conversa para perguntas sobre código.
- Respostas com exemplos e explicações em português.
- Integração com um modelo de código existente, escolhido após testes de licença, custo e qualidade.
- Histórico de conversa simples e controles de privacidade.
- Execução de código fora do escopo inicial: respostas devem ser revisadas e testadas pelo usuário.

## Etapas
1. **Definir o escopo:** escolher linguagens prioritárias, plataforma inicial, orçamento e requisitos de privacidade.
2. **Testar um modelo-base:** comparar opções disponíveis usando uma pequena coleção de tarefas representativas e registrar resultados, licença, recursos e custos.
3. **Criar o protótipo:** desenvolver a interface e integrar o modelo escolhido, com tratamento de erros e sem expor credenciais.
4. **Avaliar:** medir qualidade com tarefas separadas dos exemplos de desenvolvimento, incluindo correção funcional, clareza e segurança das sugestões.
5. **Especializar:** só depois considerar ajuste fino, se houver dados autorizados e recursos suficientes. Documentar a origem, licença, preparação e uso dos dados.
6. **Publicar com cuidado:** testar, documentar limitações e permitir feedback antes de ampliar o acesso.

## Dados e segurança
Usar apenas dados com licença ou autorização adequada, remover segredos e dados pessoais e respeitar as condições de uso. Não enviar código privado a serviços externos sem avisar e obter autorização. Nunca executar automaticamente código gerado; se a execução for adicionada, isolá-la e limitar seus recursos.

## Decisões em aberto
- Quais linguagens serão prioridade?
- A primeira versão será web, Android ou outra plataforma?
- O modelo será local, hospedado ou acessado por API?
- Quais recursos e orçamento estarão disponíveis para treinamento e operação?
