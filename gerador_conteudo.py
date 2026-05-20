"""
Mockup: gera HTML com cards educacionais lúdicos a partir de uma lista de tópicos
e um contexto de projeto, usando a Claude API.

Uso básico:
    from gerador_conteudo import gerar_html_conteudo

    topicos = ["recursão", "complexidade O(n)", "estruturas de dados"]
    contexto = {
        "titulo": "App de organização de tarefas com priorização inteligente",
        "descricao": "Um app que ordena tarefas por urgência usando um algoritmo de ranking.",
        "publico_alvo": "estudantes do ensino médio aprendendo programação"
    }
    html = gerar_html_conteudo(topicos, contexto)
    print(html)
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Any

import anthropic
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Modelo estruturado retornado pela Claude API para cada tópico
# ---------------------------------------------------------------------------

class BlocoConteudo(BaseModel):
    """Um bloco de conteúdo educacional para um único tópico."""

    tema: str = Field(description="Nome do tema, curto e atrativo.")
    emoji: str = Field(
        description="Um único emoji que represente o tema visualmente (ex: 🧩, 🚀, 🧠)."
    )
    breve_descricao: str = Field(
        description=(
            "Uma frase curta (máx 120 caracteres) explicando o tema de forma intrigante. "
            "Vai aparecer como tooltip ao passar o mouse no card."
        )
    )
    explicacao_conceito: str = Field(
        description=(
            "Explicação do conceito em linguagem acessível para ensino médio, com analogias "
            "do dia a dia. 2 a 4 parágrafos curtos."
        )
    )
    aplicacao_contexto: str = Field(
        description=(
            "Como esse conceito se aplica especificamente ao projeto descrito no contexto. "
            "Seja concreto: cite partes do projeto e mostre por que o tema importa ali."
        )
    )
    queries_pesquisa: list[str] = Field(
        description=(
            "3 a 5 queries de pesquisa no Google que ajudam o estudante a se aprofundar. "
            "Devem ser em português, específicas e variadas (definição, exemplos, vídeos, etc.)."
        ),
        min_length=3,
        max_length=5,
    )


# ---------------------------------------------------------------------------
# Geração via Claude
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
Você é um professor que explica conceitos técnicos para estudantes de ensino médio que estão \
dando os primeiros passos em programação. Seu jeito de ensinar tem três regras de ouro:

1. **Linguagem acessível, nunca infantilizada.** Use analogias do cotidiano (jogos, redes sociais, \
   esportes, filmes), mas trate o estudante como inteligente. Sem "tá ligado?" forçado.

2. **Conexão com o projeto.** Sempre amarre o conceito ao projeto que o estudante está vendo. \
   O objetivo é que ele entenda *por que* isso importa pra construir aquilo que ele quer construir, \
   não que decore uma definição genérica.

3. **Curiosidade > Completude.** Você não está escrevendo um livro didático. Você está plantando \
   uma sementinha: "olha que doido, dá pra fazer isso?". Deixe o estudante com vontade de \
   clicar nos links pra descobrir mais.

Evite jargão técnico sem definição. Quando precisar usar um termo técnico, explique-o em \
parênteses ou na sequência. Seja caloroso, mas direto — sem enrolação.

Crie isso com um maximo de 80 palavras, sem ser muito extenso.
"""


def _gerar_bloco(
    client: anthropic.Anthropic,
    topico: str,
    contexto_serializado: str,
) -> BlocoConteudo:
    """Chama Claude uma vez para gerar o conteúdo de um único tópico.

    Usa prompt caching no system prompt + contexto (ambos estáveis entre chamadas),
    então a partir do segundo tópico essas partes vêm do cache (~90% mais barato).
    """
    response = client.messages.parse(
        model="claude-opus-4-7",
        max_tokens=2048,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
            },
            {
                "type": "text",
                "text": f"Contexto do projeto que o estudante está estudando:\n\n{contexto_serializado}",
                "cache_control": {"type": "ephemeral"},
            },
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    f"Gere um bloco de conteúdo educacional sobre o tema: **{topico}**.\n\n"
                    f"Lembre-se: amarre a explicação ao projeto do contexto, e deixe o estudante "
                    f"curioso pra clicar nos links e aprender mais."
                ),
            }
        ],
        output_format=BlocoConteudo,
    )
    return response.parsed_output


def gerar_blocos(
    topicos: list[str],
    contexto: dict[str, Any],
    *,
    client: anthropic.Anthropic | None = None,
) -> list[BlocoConteudo]:
    """Gera um BlocoConteudo para cada tópico explicitamente fornecido.

    Use esta função quando você JÁ SABE quais conceitos quer cobrir. Para deixar o
    Claude decidir quantos e quais conceitos cobrir, use `gerar_blocos_para_exercicio`.
    """
    client = client or anthropic.Anthropic()
    contexto_serializado = json.dumps(contexto, ensure_ascii=False, indent=2, sort_keys=True)

    blocos: list[BlocoConteudo] = []
    for topico in topicos:
        blocos.append(_gerar_bloco(client, topico, contexto_serializado))
    return blocos


# ---------------------------------------------------------------------------
# Geração automática: Claude decide quantos e quais blocos criar
# ---------------------------------------------------------------------------

class ConjuntoBlocosConteudo(BaseModel):
    """Conjunto de blocos para um exercício — quantidade decidida pelo modelo."""

    blocos: list[BlocoConteudo] = Field(
        description=(
            "Conjunto de blocos cobrindo TODOS os conceitos relevantes para esse exercício. "
            "Decida você a quantidade — não há número fixo. Crie quantos forem necessários "
            "para que o estudante consiga entender e construir o exercício, sem inflar com "
            "tópicos só tangentes nem deixar lacunas importantes. Costuma ficar entre 3 e 8, "
            "mas siga o que o exercício pede. Ordene do mais fundamental para o mais avançado."
        ),
        min_length=2,
        max_length=12,
    )


def gerar_blocos_para_exercicio(
    descricao_exercicio: str,
    contexto: dict[str, Any],
    *,
    client: anthropic.Anthropic | None = None,
) -> list[BlocoConteudo]:
    """Gera o conjunto completo de blocos para um exercício em UMA chamada à Claude API.

    Diferente de `gerar_blocos`, aqui o Claude decide quantos blocos e quais conceitos
    cobrir, baseado na descrição do exercício. Use quando você quer cobertura completa
    sem precisar enumerar os tópicos à mão.

    A descrição do exercício deve ser específica o suficiente para o modelo entender o
    escopo (título, arquivo entregue, requisitos, mecânicas). O contexto descreve o
    projeto como um todo e fica em prompt cache entre chamadas para exercícios distintos.
    """
    client = client or anthropic.Anthropic()
    contexto_serializado = json.dumps(contexto, ensure_ascii=False, indent=2, sort_keys=True)

    response = client.messages.parse(
        model="claude-opus-4-7",
        max_tokens=8192,
        thinking={"type": "adaptive"},
        system=[
            {"type": "text", "text": SYSTEM_PROMPT},
            {
                "type": "text",
                "text": f"Contexto do projeto que o estudante está estudando:\n\n{contexto_serializado}",
                "cache_control": {"type": "ephemeral"},
            },
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    "Gere um conjunto de blocos educacionais para o exercício abaixo. "
                    "Você decide quantos blocos criar — cubra todos os conceitos centrais "
                    "que o estudante precisa, sem repetir nem inflar. Cada bloco deve ser "
                    "autônomo (faz sentido lido sozinho) e amarrado ao exercício específico.\n\n"
                    f"=== EXERCÍCIO ===\n{descricao_exercicio}\n=== FIM ==="
                ),
            }
        ],
        output_format=ConjuntoBlocosConteudo,
    )
    return response.parsed_output.blocos


# ---------------------------------------------------------------------------
# Renderização HTML
# ---------------------------------------------------------------------------

_CSS = """\
<style>
  .cma-tooltip-wrap {
    --cma-bg: #0f172a;
    --cma-card-bg: rgba(255, 255, 255, 0.06);
    --cma-card-border: rgba(255, 255, 255, 0.12);
    --cma-text: #e2e8f0;
    --cma-text-dim: #94a3b8;
    --cma-accent: #a78bfa;

    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    color: var(--cma-text);
    background: linear-gradient(160deg, #0f172a 0%, #1e1b4b 100%);
    padding: 24px 20px;
    border-radius: 16px;
    max-width: 420px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.4);
  }

  .cma-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 20px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--cma-card-border);
  }

  .cma-header h2 {
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }

  .cma-xp {
    background: linear-gradient(135deg, #a78bfa, #f472b6);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    color: white;
    box-shadow: 0 4px 12px rgba(167, 139, 250, 0.3);
  }

  .cma-cards { display: flex; flex-direction: column; gap: 12px; }

  details.cma-card {
    background: var(--cma-card-bg);
    border: 1px solid var(--cma-card-border);
    border-radius: 12px;
    overflow: hidden;
    transition: all 0.2s ease;
    position: relative;
  }

  details.cma-card:hover {
    transform: translateY(-2px);
    border-color: var(--cma-accent);
    box-shadow: 0 8px 24px rgba(167, 139, 250, 0.15);
  }

  details.cma-card[open] {
    background: rgba(167, 139, 250, 0.08);
    border-color: var(--cma-accent);
  }

  summary.cma-summary {
    list-style: none;
    padding: 14px 16px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 12px;
    user-select: none;
    position: relative;
  }

  summary.cma-summary::-webkit-details-marker { display: none; }

  .cma-emoji {
    font-size: 24px;
    line-height: 1;
    flex-shrink: 0;
    filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.2));
  }

  .cma-tema {
    flex: 1;
    font-weight: 600;
    font-size: 15px;
  }

  .cma-chevron {
    color: var(--cma-text-dim);
    font-size: 12px;
    transition: transform 0.2s ease;
  }

  details[open] .cma-chevron { transform: rotate(180deg); color: var(--cma-accent); }

  /* Tooltip — aparece no hover sobre o summary, some quando aberto */
  .cma-tooltip {
    position: absolute;
    bottom: calc(100% + 8px);
    left: 50%;
    transform: translateX(-50%) translateY(4px);
    background: #1e1b4b;
    color: var(--cma-text);
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 400;
    line-height: 1.4;
    white-space: normal;
    width: max-content;
    max-width: 260px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.15s ease, transform 0.15s ease;
    z-index: 10;
    border: 1px solid var(--cma-accent);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
  }

  .cma-tooltip::after {
    content: "";
    position: absolute;
    top: 100%;
    left: 50%;
    transform: translateX(-50%);
    border: 6px solid transparent;
    border-top-color: var(--cma-accent);
  }

  summary.cma-summary:hover .cma-tooltip {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
  }

  details[open] .cma-tooltip { display: none; }

  .cma-body {
    padding: 4px 16px 16px;
    animation: cma-slideDown 0.25s ease;
  }

  @keyframes cma-slideDown {
    from { opacity: 0; transform: translateY(-6px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .cma-section { margin-top: 14px; }
  .cma-section:first-child { margin-top: 8px; }

  .cma-section-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--cma-accent);
    margin-bottom: 6px;
  }

  .cma-section p {
    margin: 0 0 8px 0;
    font-size: 14px;
    line-height: 1.55;
    color: var(--cma-text);
  }
  .cma-section p:last-child { margin-bottom: 0; }

  .cma-links { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 6px; }

  .cma-links a {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    background: rgba(167, 139, 250, 0.08);
    border: 1px solid rgba(167, 139, 250, 0.2);
    border-radius: 8px;
    color: var(--cma-text);
    text-decoration: none;
    font-size: 13px;
    transition: all 0.15s ease;
  }

  .cma-links a:hover {
    background: rgba(167, 139, 250, 0.18);
    border-color: var(--cma-accent);
    transform: translateX(2px);
  }

  .cma-links a::before { content: "🔍"; font-size: 12px; }
</style>
"""


def _texto_para_paragrafos(texto: str) -> str:
    """Converte texto multi-linha em parágrafos HTML, escapando entidades básicas."""
    import html

    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    return "".join(f"<p>{html.escape(p)}</p>" for p in paragrafos)


def _query_para_link_google(query: str) -> str:
    """Constrói uma URL de pesquisa no Google a partir de uma query."""
    import html

    url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
    return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{html.escape(query)}</a>'


def renderizar_html(blocos: list[BlocoConteudo]) -> str:
    """Renderiza a lista de blocos como um snippet HTML colável."""
    import html

    cards = []
    for bloco in blocos:
        links = "".join(f"<li>{_query_para_link_google(q)}</li>" for q in bloco.queries_pesquisa)
        cards.append(
            f"""
        <details class="cma-card">
          <summary class="cma-summary">
            <span class="cma-emoji">{html.escape(bloco.emoji)}</span>
            <span class="cma-tema">{html.escape(bloco.tema)}</span>
            <span class="cma-chevron">▼</span>
            <span class="cma-tooltip">{html.escape(bloco.breve_descricao)}</span>
          </summary>
          <div class="cma-body">
            <div class="cma-section">
              <div class="cma-section-label">O conceito</div>
              {_texto_para_paragrafos(bloco.explicacao_conceito)}
            </div>
            <div class="cma-section">
              <div class="cma-section-label">No seu projeto</div>
              {_texto_para_paragrafos(bloco.aplicacao_contexto)}
            </div>
            <div class="cma-section">
              <div class="cma-section-label">Vai mais fundo</div>
              <ul class="cma-links">{links}</ul>
            </div>
          </div>
        </details>"""
        )

    cards_html = "".join(cards)
    total = len(blocos)
    return f"""{_CSS}
<div class="cma-tooltip-wrap">
  <div class="cma-header">
    <h2>📚 Conceitos do seu projeto</h2>
    <span class="cma-xp">{total} desbloqueáveis</span>
  </div>
  <div class="cma-cards">{cards_html}
  </div>
</div>
"""


# ---------------------------------------------------------------------------
# API de alto nível
# ---------------------------------------------------------------------------

def gerar_html_conteudo(
    topicos: list[str],
    contexto: dict[str, Any],
    *,
    client: anthropic.Anthropic | None = None,
) -> str:
    """Função principal: lista de tópicos + contexto → HTML pronto para integrar."""
    blocos = gerar_blocos(topicos, contexto, client=client)
    return renderizar_html(blocos)


# ---------------------------------------------------------------------------
# Exemplo de uso
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    topicos_exemplo = [
        "input",
        "printf",
        "operadores logicos (and not or)",
        "if/else",
		"main",
		"executar um arquivo python"
    ]

    contexto_exemplo = {
        "titulo": "Exercício 3: Verificador de Acesso",
        "descricao": (
            "Crie um programa (acesso.py) que verifica se uma pessoa pode entrar em um evento. As regras são:",
			"Menores de 16 anos não entram, independente de qualquer coisa.",
			"A partir de 16 anos, é preciso ter ingresso ou estar na lista VIP.",
			"Quem tem ingresso e está na lista VIP recebe uma mensagem especial de boas-vindas."
        ),
        "tecnologias": ["Python"],
        "publico_alvo": "estudantes do ensino médio",
    }

    html_final = gerar_html_conteudo(topicos_exemplo, contexto_exemplo)

    arquivo_saida = "saida_exemplo.html"
    with open(arquivo_saida, "w", encoding="utf-8") as f:
        f.write(html_final)
    print(f"HTML gerado em: {arquivo_saida}")
