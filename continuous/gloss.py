"""Pseudo-glosses and intents for the LIBRAS-EQT-UECE labels (a first draft, to be reviewed by Libras signers).

The release has no glosses, only the Portuguese sentence. To train a first stage that recognises *signs* rather than
Portuguese grammar, each Portuguese word is mapped to a pseudo-gloss:

* articles, most prepositions, the copula and a few function words are dropped (Libras does not sign them);
* inflected forms are reduced to one token per lemma (paguei, paga, pagar -> PAGAR; caiu, cair -> CAIR);
* spelled-out numbers and digits become one token (dez, 10 -> 10);
* everything else is kept in Portuguese order, in capitals.

This is an approximation: the order stays Portuguese (CTC needs the order of the signs, which only real glosses
would give), and the drop list is a guess. ``GLOSS`` is a plain table so a signer can correct it line by line.

``INTENT`` groups the 175 distinct labels into meanings (religar a energia, mudar o vencimento...), the way an
application with a fixed menu would. It is also a draft, built from keywords and checked by hand.
"""
from __future__ import annotations

# Portuguese word -> pseudo-gloss; "" = not signed (dropped). Every word of the 166-word vocabulary is listed.
GLOSS: dict[str, str] = {
    # dropped: articles, prepositions, contractions, copula, conjunction "que"
    "a": "", "o": "", "as": "", "os": "", "um": "", "uma": "",
    "de": "", "da": "", "do": "", "na": "", "no": "", "em": "", "pelo": "", "por": "", "para": "", "com": "",
    "sobre": "", "que": "", "é": "", "está": "", "estou": "", "há": "",
    # verbs -> one lemma
    "alterar": "ALTERAR", "atualizar": "ATUALIZAR", "avançar": "AVANÇAR", "cadastar": "CADASTRAR",
    "cadastrar": "CADASTRAR", "cair": "CAIR", "caiu": "CAIR", "confirmo": "CONFIRMAR", "consultar": "CONSULTAR",
    "desejo": "DESEJAR", "emitir": "EMITIR", "enviar": "ENVIAR", "escolher": "ESCOLHER", "existem": "TER",
    "falta": "FALTAR", "faltando": "FALTAR", "faltar": "FALTAR", "faltou": "FALTAR", "haver": "TER", "tem": "TER",
    "imprimir": "IMPRIMIR", "informar": "INFORMAR", "ir": "IR", "ligada": "LIGAR", "liguem": "LIGAR",
    "mexeram": "MEXER", "modificar": "MODIFICAR", "mudar": "MUDAR", "oscilando": "OSCILAR", "oscilar": "OSCILAR",
    "oscilou": "OSCILAR", "paga": "PAGAR", "pagar": "PAGAR", "pago": "PAGAR", "paguei": "PAGAR",
    "quebraram": "QUEBRAR", "quero": "QUERER", "receber": "RECEBER", "registrar": "REGISTRAR",
    "religar": "RELIGAR", "religação": "RELIGAR", "saber": "SABER", "sei": "SABER", "solicitar": "SOLICITAR",
    "tentar": "TENTAR", "ver": "VER", "voltar": "VOLTAR", "volta": "VOLTAR",
    # nouns, plural -> singular
    "cartão": "CARTÃO", "casa": "CASA", "conta": "CONTA", "contas": "CONTA", "consumo": "CONSUMO", "cpf": "CPF",
    "cômodo": "CÔMODO", "cômodos": "CÔMODO", "data": "DATA", "detalhes": "DETALHE", "dia": "DIA", "dias": "DIA",
    "e-mail": "EMAIL", "email": "EMAIL", "energia": "ENERGIA", "fatura": "FATURA", "faturas": "FATURA",
    "faturamento": "FATURAMENTO", "fim": "FIM", "fios": "FIO", "forma": "FORMA", "histórico": "HISTÓRICO",
    "informações": "INFORMAÇÃO", "intervenção": "INTERVENÇÃO", "luz": "LUZ", "motivo": "MOTIVO", "mês": "MÊS",
    "número": "NÚMERO", "pagamento": "PAGAMENTO", "pessoas": "PESSOA", "pix": "PIX", "poste": "POSTE",
    "praia": "PRAIA", "página": "PÁGINA", "raio": "RAIO", "rede": "REDE", "rua": "RUA", "serviço": "SERVIÇO",
    "serviços": "SERVIÇO", "terceiros": "TERCEIROS", "urgência": "URGÊNCIA", "vencimento": "VENCIMENTO",
    "via": "VIA", "whatsapp": "WHATSAPP", "árvore": "ÁRVORE",
    # numbers
    "01": "1", "10": "10", "dez": "10", "15": "15", "quinze": "15", "30": "30", "trinta": "30", "sete": "7",
    "2ª": "SEGUNDA", "segunda": "SEGUNDA", "primeira": "PRIMEIRA",
    # pronouns and possessives (signed in Libras)
    "eu": "EU", "meu": "MEU", "minha": "MEU", "minhas": "MEU", "este": "ESTE",
    # adjectives, adverbs, others
    "abertas": "ABERTO", "aberto": "ABERTO", "ainda": "AINDA", "alguns": "ALGUM", "anterior": "ANTERIOR",
    "certo": "CERTO", "comum": "COMUM", "crédito": "CRÉDITO", "débito": "DÉBITO", "desatualizado": "DESATUALIZADO",
    "digital": "DIGITAL", "errado": "ERRADO", "fraca": "FRACO", "instável": "INSTÁVEL", "já": "JÁ", "mais": "MAIS",
    "menos": "MENOS", "mesmo": "MESMO", "não": "NÃO", "novamente": "NOVAMENTE", "obrigado": "OBRIGADO", "oi": "OI",
    "ou": "OU", "outras": "OUTRO", "outro": "OUTRO", "outros": "OUTRO", "principal": "PRINCIPAL",
    "próxima": "PRÓXIMO", "sem": "SEM", "sim": "SIM", "simplificada": "SIMPLIFICADO", "somente": "SOMENTE",
    "toda": "TODO", "todas": "TODO", "tudo": "TUDO",
}


def to_gloss(words) -> tuple:
    """Portuguese words -> pseudo-gloss tokens. Unknown words are kept in capitals (so nothing is silently lost)."""
    out = []
    for w in words:
        g = GLOSS.get(w, w.upper())
        if g:
            out.append(g)
    return tuple(out)


# Intent rules, first match wins: (intent, any of these substrings of the label in lower case).
_INTENT_RULES = [
    ("navegar", ["página", "avançar", "voltar para", "ir para o fim", "próxima", "tentar novamente"]),
    ("forma_de_pagamento", ["forma de pagamento", "com o pix", "cartão de"]),
    ("mudar_vencimento", ["vencimento", "mudar para o dia", "alterar o dia", "escolher outro dia", "dia 0", "dia 1",
                          "dia 3"]),
    ("segunda_via", ["2ª via", "segunda via"]),
    ("consultar_fatura", ["consultar", "histórico", "ver conta digital", "ver outras contas", "ver outros serviços",
                          "eu quero ver"]),
    ("conta_digital", ["conta digital"]),
    ("receber_fatura", ["receber", "enviar para"]),
    ("cadastrar_contato", ["cadastrar", "cadastar", "desatualizado", "não é mais o meu e-mail"]),
    ("informar_pagamento", ["paguei", "conta está paga", "confirmo o pagamento", "desejo do mês de"]),
    ("pagar", ["pagar", "contas abertas", "contas em aberto"]),
    ("religar_energia", ["religar", "religação", "liguem", "ligada", "de volta"]),
    ("ocorrencia_na_rede", ["poste", "árvore", "raio", "fios", "mexeram"]),
    ("oscilacao", ["oscil", "instável", "fraca"]),
    ("falta_de_energia", ["sem energia", "sem luz", "falt", "não tem energia", "caiu", "alguns cômodos",
                          "casa toda"]),
    ("informacoes", ["informações"]),
    ("identificacao", ["cpf", "número da conta"]),
    ("confirmar", ["sim", "certo"]),
    ("recusar", ["não"]),
]


def intent_of(label_words) -> str:
    """Intent of a label (a sequence of Portuguese words). Single words without a rule get 'sinal:<word>'."""
    s = " ".join(label_words)
    for name, keys in _INTENT_RULES:
        if any(k in s for k in keys):
            return name
    return f"sinal:{s}" if len(label_words) == 1 else "outro"


def _f1(a, b) -> float:
    """Overlap of two token multisets, ignoring order (Libras order differs from Portuguese anyway)."""
    from collections import Counter
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if a and b else 0.0


def nearest(tokens, candidates):
    """Index of the candidate token sequence closest to ``tokens``: most shared tokens (F1, order ignored), then
    the smallest edit distance, then the shortest."""
    from continuous.ctc import edit_distance
    tokens = list(tokens)
    return min(range(len(candidates)), key=lambda k: (-_f1(tokens, list(candidates[k])),
                                                      edit_distance(list(candidates[k]), tokens),
                                                      len(candidates[k])))
