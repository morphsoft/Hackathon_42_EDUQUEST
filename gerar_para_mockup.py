"""
Pipeline build-time: chama a Claude API uma vez por exercício, deixa o modelo
decidir quantos blocos criar para cobrir todos os conceitos relevantes daquele
exercício, e injeta o resultado no lugar dos cards mockados em mockup.html.

USO:
    # 1. Configure a chave da API
    export ANTHROPIC_API_KEY=sk-ant-...

    # 2. Gera tudo do zero (chama a API) + aplica no mockup.html
    python3 gerar_para_mockup.py

    # 3. Sem rechamar a API (usa conteudo_gerado.json já existente)
    python3 gerar_para_mockup.py --cache-only

    # 4. Regera só o exercício 2
    python3 gerar_para_mockup.py --exercicio 2

O JSON intermediário (conteudo_gerado.json) deixa você revisar/editar à mão
antes de aplicar no HTML. Edite o JSON, rode --cache-only, pronto.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import anthropic

from gerador_conteudo import BlocoConteudo, gerar_blocos_para_exercicio


# ---------------------------------------------------------------------------
# Configuração dos exercícios — tópicos e contexto por exercício do mockup
# ---------------------------------------------------------------------------

CONTEXTO_PROJETO = {
    "titulo": "Projeto 1: De Volta ao Código",
    "descricao": (
        "Projeto de revisão para alunos do ensino médio no início do Bimestre 2. "
        "Retoma os fundamentos de Python do bimestre anterior — variáveis, input/output, "
        "operadores aritméticos, condicionais, operadores lógicos — e introduz módulos da "
        "biblioteca padrão. Cada exercício acrescenta uma camada de complexidade."
    ),
    "linguagem": "Python",
    "publico_alvo": "estudantes do ensino médio dando os primeiros passos em programação",
}


EXERCICIOS = [
    {
        "id": 1,
        "titulo": "Calculadora de Gorjeta",
        "arquivo": "gorjeta.py",
        "descricao_exercicio": (
            "Programa que pede o nome do restaurante, valor da conta, percentual de gorjeta "
            "e número de pessoas. Exibe gorjeta, total com gorjeta e quanto cada pessoa paga, "
            "usando float() para a conta, int() para pessoas, e f-strings com :.2f para formatar."
        ),
    },
    {
        "id": 2,
        "titulo": "Classificador de Notas",
        "arquivo": "classificador.py",
        "descricao_exercicio": (
            "Programa que lê 3 notas, calcula a média e classifica como Aprovado (≥ 6), "
            "Recuperação (≥ 5 e < 6) ou Reprovado (< 5) usando if/elif/else."
        ),
    },
    {
        "id": 3,
        "titulo": "Verificador de Acesso",
        "arquivo": "acesso.py",
        "descricao_exercicio": (
            "Programa que decide se uma pessoa pode entrar num evento: menores de 16 são "
            "barrados; a partir de 16 precisam de ingresso OU lista VIP; quem tem ingresso E "
            "está na lista VIP recebe mensagem especial. Usa operadores lógicos and/or."
        ),
    },
    {
        "id": 4,
        "titulo": "Pedra, Papel e Tesoura",
        "arquivo": "jogo.py",
        "descricao_exercicio": (
            "Jogo onde o usuário escolhe pedra/papel/tesoura e o computador escolhe "
            "aleatoriamente com random.choice(). Determina vencedor por if/elif/else."
        ),
    },
]


# ---------------------------------------------------------------------------
# Mapeamento emoji → ícone Lucide (alinhado com o mockup)
# ---------------------------------------------------------------------------

EMOJI_PARA_LUCIDE = {
    # Cálculo / matemática
    "🧮": "calculator", "➗": "divide", "✖️": "x", "➕": "plus", "➖": "minus",
    "📊": "chart-bar", "📈": "trending-up", "📉": "trending-down",
    # Texto / strings
    "💬": "type", "📝": "pen-line", "✍️": "pen-tool", "📄": "file-text", "🔤": "case-sensitive",
    # Controle de fluxo
    "🔀": "git-fork", "🔁": "repeat", "🔂": "repeat-1", "↩️": "corner-down-left",
    "📏": "arrow-down-narrow-wide", "⚖️": "scale",
    # Lógica
    "🧩": "puzzle", "🧠": "brain", "🤔": "circle-help",
    "✅": "square-check", "❌": "circle-x", "☑️": "check-square",
    # Validação / target
    "🎯": "target", "🛡️": "shield-check", "🔍": "search", "🔎": "search-check",
    # Módulos / pacotes
    "📦": "package", "🧰": "wrench", "🔧": "wrench", "⚙️": "settings",
    # Aleatoriedade / jogos
    "🎲": "dices", "🎮": "gamepad-2", "🃏": "spade",
    # Coleções
    "📋": "list", "📚": "book-open", "🗂️": "folder", "🗃️": "archive",
    # Tempo / outros
    "⏰": "clock", "⏱️": "timer", "🚀": "rocket", "💡": "lightbulb", "⭐": "star", "🔔": "bell",
}

ICONE_LUCIDE_PADRAO = "lightbulb"


def emoji_para_lucide(emoji: str) -> str:
    """Converte um emoji para um nome de ícone Lucide; cai em 'lightbulb' como fallback."""
    return EMOJI_PARA_LUCIDE.get(emoji.strip(), ICONE_LUCIDE_PADRAO)


# ---------------------------------------------------------------------------
# Renderização HTML compatível com mockup.html (classes concept-card)
# ---------------------------------------------------------------------------

def _texto_em_paragrafos(texto: str) -> str:
    """Quebra texto em <p>...</p>, preservando parágrafos separados por linha em branco."""
    paragrafos = [p.strip() for p in texto.split("\n\n") if p.strip()]
    if not paragrafos:
        return ""
    return "".join(f"<p>{_inline_code(html.escape(p))}</p>" for p in paragrafos)


def _inline_code(texto: str) -> str:
    """Converte `código` markdown em <code>...</code> sem mexer no resto do escape."""
    # Roda depois do html.escape, então `código` virou `código` (mesmo). Pega exatamente isso.
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", texto)


def _query_para_link(query: str) -> str:
    url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
    return f'<li><a href="{url}" target="_blank" rel="noopener">{html.escape(query)}</a></li>'


def renderizar_concept_card(bloco: BlocoConteudo) -> str:
    """Um <details class="concept-card"> renderizado igual aos mocks do mockup.html."""
    icone = emoji_para_lucide(bloco.emoji)
    links_html = "".join(_query_para_link(q) for q in bloco.queries_pesquisa)
    return f"""
                <details class="concept-card">
                    <summary class="concept-summary">
                        <i data-lucide="{icone}" class="concept-icon"></i>
                        <span class="concept-name">{html.escape(bloco.tema)}</span>
                        <i data-lucide="chevron-down" class="concept-chevron w-3.5 h-3.5"></i>
                        <span class="concept-tooltip">{html.escape(bloco.breve_descricao)}</span>
                    </summary>
                    <div class="concept-body">
                        <div class="concept-section">
                            <div class="concept-section-label">O conceito</div>
                            {_texto_em_paragrafos(bloco.explicacao_conceito)}
                        </div>
                        <div class="concept-section">
                            <div class="concept-section-label">No seu projeto</div>
                            {_texto_em_paragrafos(bloco.aplicacao_contexto)}
                        </div>
                        <div class="concept-section">
                            <div class="concept-section-label">Vai mais fundo</div>
                            <ul class="concept-links">{links_html}</ul>
                        </div>
                    </div>
                </details>"""


def renderizar_aside_exercicio(exercicio_id: int, blocos: list[BlocoConteudo]) -> str:
    """O <aside> inteiro da coluna direita de um exercício."""
    cards_html = "".join(renderizar_concept_card(b) for b in blocos)
    return (
        f'<aside class="exercise-concepts" data-concepts="{exercicio_id}">\n'
        f'                <div class="concepts-header">\n'
        f'                    <span class="concepts-title"><i data-lucide="book-open" '
        f'class="concepts-title-icon"></i> Conceitos relacionados</span>\n'
        f'                    <span class="concepts-badge">{len(blocos)} cards</span>\n'
        f'                </div>{cards_html}\n'
        f'            </aside>'
    )


# ---------------------------------------------------------------------------
# Aplicação no mockup.html
# ---------------------------------------------------------------------------

ASIDE_PATTERN = re.compile(
    r'<aside class="exercise-concepts" data-concepts="(\d+)">.*?</aside>',
    re.DOTALL,
)


def aplicar_no_mockup(
    mockup_path: Path,
    conteudo_por_exercicio: dict[int, list[BlocoConteudo]],
) -> int:
    """Substitui cada <aside data-concepts="N"> pelo HTML gerado. Retorna nº de substituições."""
    html_src = mockup_path.read_text(encoding="utf-8")
    substituicoes = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal substituicoes
        ex_id = int(match.group(1))
        blocos = conteudo_por_exercicio.get(ex_id)
        if blocos is None:
            return match.group(0)  # exercício não gerado nessa execução; mantém o atual
        substituicoes += 1
        return renderizar_aside_exercicio(ex_id, blocos)

    novo_html = ASIDE_PATTERN.sub(_sub, html_src)
    mockup_path.write_text(novo_html, encoding="utf-8")
    return substituicoes


# ---------------------------------------------------------------------------
# Cache JSON (intermediário, revisável à mão)
# ---------------------------------------------------------------------------

def salvar_cache(cache_path: Path, conteudo: dict[int, list[BlocoConteudo]]) -> None:
    serializado = {
        str(ex_id): [b.model_dump() for b in blocos]
        for ex_id, blocos in conteudo.items()
    }
    cache_path.write_text(
        json.dumps(serializado, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def carregar_cache(cache_path: Path) -> dict[int, list[BlocoConteudo]]:
    if not cache_path.exists():
        return {}
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    return {
        int(ex_id): [BlocoConteudo(**b) for b in blocos]
        for ex_id, blocos in raw.items()
    }


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def gerar_para_exercicio(
    client: anthropic.Anthropic,
    exercicio: dict[str, Any],
) -> list[BlocoConteudo]:
    """Pede ao Claude pra decidir quantos blocos criar e gera todos numa só chamada.

    O CONTEXTO_PROJETO fica no system (cacheable entre os 4 exercícios), e a descrição
    específica do exercício vai na mensagem do usuário.
    """
    descricao = (
        f"Exercício {exercicio['id']}: {exercicio['titulo']}\n"
        f"Arquivo a entregar: {exercicio['arquivo']}\n\n"
        f"{exercicio['descricao_exercicio']}"
    )
    return gerar_blocos_para_exercicio(descricao, CONTEXTO_PROJETO, client=client)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mockup", default="mockup.html", help="Caminho do mockup.html (default: ./mockup.html)")
    parser.add_argument("--cache", default="conteudo_gerado.json", help="Caminho do JSON intermediário")
    parser.add_argument("--cache-only", action="store_true",
                        help="Não chama a API; usa apenas o JSON existente e aplica no mockup.")
    parser.add_argument("--exercicio", type=int, action="append", metavar="N",
                        help="Regera só o exercício N (pode repetir: --exercicio 1 --exercicio 3).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Gera/lê o JSON mas não escreve no mockup.html.")
    args = parser.parse_args()

    mockup_path = Path(args.mockup)
    cache_path = Path(args.cache)

    if not mockup_path.exists():
        print(f"erro: {mockup_path} não existe", file=sys.stderr)
        return 1

    conteudo = carregar_cache(cache_path)

    if args.cache_only:
        if not conteudo:
            print(f"erro: --cache-only mas {cache_path} está vazio/inexistente", file=sys.stderr)
            return 1
        print(f"Usando cache de {cache_path} ({len(conteudo)} exercícios).")
    else:
        client = anthropic.Anthropic()
        alvos = args.exercicio or [ex["id"] for ex in EXERCICIOS]
        for exercicio in EXERCICIOS:
            if exercicio["id"] not in alvos:
                continue
            print(f"[exercício {exercicio['id']}] {exercicio['titulo']} — pedindo ao Claude pra decidir os tópicos...")
            try:
                blocos = gerar_para_exercicio(client, exercicio)
            except anthropic.APIError as e:
                print(f"  erro de API: {e}", file=sys.stderr)
                return 2
            conteudo[exercicio["id"]] = blocos
            print(f"  ok — {len(blocos)} bloco(s): {[b.tema for b in blocos]}")
        salvar_cache(cache_path, conteudo)
        print(f"Cache salvo em {cache_path}.")

    if args.dry_run:
        print("--dry-run: mockup.html não foi modificado.")
        return 0

    n = aplicar_no_mockup(mockup_path, conteudo)
    print(f"{mockup_path}: {n} bloco(s) <aside> substituído(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
