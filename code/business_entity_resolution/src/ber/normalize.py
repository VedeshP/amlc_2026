"""Text normalisation for business names and addresses (vectorised with polars).

Everything here is rule-based and language-agnostic enough to run on unseen
countries (France appears only in test): transliteration to ASCII, lowercasing,
punctuation removal, abbreviation canonicalisation and legal-suffix stripping.

Produced columns (see `normalize_frame`):
  name_norm   : cleaned full name
  name_core   : name without legal suffixes / honorifics / noise tokens
  name_skel   : consonant skeleton of name_core (robust to transliteration vowels)
  addr_norm   : cleaned address with canonical abbreviations
  addr_num    : numeric tokens of the address, space-joined
"""
import polars as pl
from anyascii import anyascii

# bump when the output of normalize_frame changes: cached parquets carry it in their name
NORM_VERSION = "v3"

# ------------------------------------------------------------------ vocab ---

LEGAL_TOKENS = {
    # US / generic
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co",
    "company", "lp", "llp", "pllc", "pc", "plc", "pa", "dba", "the", "and", "of",
    "esq", "dmd", "md", "dds", "cpa", "dr",
    # India
    "pvt", "private", "pvtltd", "opc", "ms", "shri", "sri", "shree", "smt", "mr",
    "m", "s",
    # ASCII transliterations of Indic-script legal words (seen in data)
    "praivet", "praibhet", "piraivet", "privet", "prayvet", "pra", "li", "limitet",
    "limited", "limitid", "elelpi", "eleelpi", "kampni", "kompani",
    # France
    "sarl", "sas", "sasu", "sa", "sci", "eurl", "snc", "scp", "selarl", "et", "de",
    "du", "des", "la", "le", "les",
}

# address abbreviations -> canonical short token (applied to both sides, so
# direction does not matter; only consistency does)
ADDR_CANON = {
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "drive": "dr", "lane": "ln", "court": "crt", "boulevard": "blvd", "bd": "blvd",
    "bvd": "blvd", "circle": "cir", "highway": "hwy", "place": "pl", "square": "sq",
    "parkway": "pkwy", "terrace": "ter", "trail": "trl", "way": "wy", "suite": "ste",
    "apartment": "apt", "floor": "fl", "building": "bldg", "unit": "unit", "north": "n",
    "south": "s", "east": "e", "west": "w", "mount": "mnt", "fort": "ft", "route": "rte",
    "number": "no", "nos": "no", "nagar": "ngr", "colony": "cly", "sector": "sec",
    "near": "nr", "opposite": "opp", "behind": "bhd", "house": "h", "hno": "h",
    "plot": "plt", "village": "vill", "vil": "vill", "post": "po", "district": "dist",
    "dt": "dist", "tehsil": "teh", "taluk": "tq", "taluka": "tq", "tal": "tq",
    "mandal": "mdl", "cross": "crs", "block": "blk", "phase": "ph",
    "extension": "extn", "ext": "extn", "industrial": "ind", "estate": "est",
    # French
    "rue": "r", "chemin": "ch", "impasse": "imp", "allee": "all",
    "quai": "qu", "q": "qu", "cours": "crs", "faubourg": "fbg", "residence": "res",
    # Indian city aliases (old / new / variant spellings seen in the data)
    "calcutta": "kolkata", "madras": "chennai", "bombay": "mumbai", "bengaluru": "bangalore",
    "trivandrum": "thiruvananthapuram", "ahmadabad": "ahmedabad", "vishakhapatnam": "visakhapatnam",
    "vizag": "visakhapatnam", "gurugram": "gurgaon", "poona": "pune", "mysuru": "mysore",
    "baroda": "vadodara", "cochin": "kochi", "calicut": "kozhikode", "banaras": "varanasi",
    "benares": "varanasi", "allahabad": "prayagraj", "belgaum": "belagavi", "mangalore": "mangaluru",
    "hubli": "hubballi", "gauhati": "guwahati", "simla": "shimla", "trichy": "tiruchirappalli",
    "tiruchirapalli": "tiruchirappalli", "pondy": "puducherry",
}

# France (test only): pool addresses name the departement ("Loire-Atlantique", "Gironde", "Nord"),
# S1 addresses the region ("Pays de la Loire", ...). Both map to one region code.
FR_ADMIN = {
    "pays de la loire": "pdl", "loire atlantique": "pdl", "maine et loire": "pdl", "vendee": "pdl",
    "sarthe": "pdl", "mayenne": "pdl",
    "nouvelle aquitaine": "naq", "gironde": "naq", "landes": "naq", "dordogne": "naq",
    "lot et garonne": "naq", "pyrenees atlantiques": "naq", "charente maritime": "naq",
    "hauts de france": "hdf", "nord": "hdf", "pas de calais": "hdf", "somme": "hdf", "aisne": "hdf",
    "oise": "hdf", "ile de france": "idf",
}
# French filler words, 'N°' (anyascii 'ndeg') and 'No' (pool only), country name, cedex
FR_ADDR_DROP = {"de", "la", "le", "les", "des", "du", "d", "l", "ndeg", "no", "n", "france", "cedex"}

# placeholder words that sources write instead of leaving a field empty
ADDR_NOISE_TOKENS = {"null", "none", "nan"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia",
    "kansas": "ks", "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms",
    "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt",
    "virginia": "va", "washington": "wa", "west virginia": "wv", "wisconsin": "wi",
    "wyoming": "wy", "district of columbia": "dc",
}

IN_STATES = {
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br",
    "chhattisgarh": "cg", "goa": "ga", "gujarat": "gj", "haryana": "hr",
    "himachal pradesh": "hp", "jharkhand": "jh", "karnataka": "ka", "kerala": "kl",
    "madhya pradesh": "mp", "maharashtra": "mh", "manipur": "mn", "meghalaya": "ml",
    "mizoram": "mz", "nagaland": "nl", "odisha": "od", "orissa": "od", "punjab": "pb",
    "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "telangana": "tg",
    "tripura": "tr", "uttar pradesh": "up", "uttarakhand": "uk", "west bengal": "wb",
    "delhi": "dl", "jammu and kashmir": "jk", "chandigarh": "ch", "puducherry": "py",
    "pondicherry": "py", "ladakh": "la",
    # common ASCII transliterations of native-script state names
    "mharastr": "mh", "uttr prdes": "up", "dilli": "dl", "tmilnatu": "tn",
    "gujrat": "gj", "krnatk": "ka", "rajsthan": "rj", "bihar": "br", "keralam": "kl",
    "pscimbng": "wb",
}

# ---------------------------------------------------------------- helpers ---


def transliterate(s: pl.Series) -> pl.Series:
    """ASCII-transliterate only the non-ASCII unique values (cheap on 10M rows)."""
    s = s.fill_null("")
    mask = s.str.contains(r"[^\x00-\x7F]")
    uniq = s.filter(mask).unique()
    if len(uniq) == 0:
        return s
    mapping = dict(zip(uniq.to_list(), (anyascii(u) for u in uniq.to_list())))
    return s.replace(mapping)


def _map_tokens(expr: pl.Expr, mapping: dict) -> pl.Expr:
    """Replace whole tokens (space separated) using a dict."""
    return (expr.str.split(" ")
                .list.eval(pl.element().replace(mapping))
                .list.join(" "))


def _drop_tokens(expr: pl.Expr, tokens: set) -> pl.Expr:
    return (expr.str.split(" ")
                .list.eval(pl.element().filter(~pl.element().is_in(list(tokens))))
                .list.join(" "))


def _squash(expr: pl.Expr) -> pl.Expr:
    return expr.str.replace_all(r"\s+", " ").str.strip_chars()


def _base_clean(expr: pl.Expr) -> pl.Expr:
    return _squash(
        expr.str.to_lowercase()
            .str.replace_all(r"&", " and ")
            .str.replace_all(r"'", "")
            .str.replace_all(r"[^a-z0-9]+", " ")
    )


# ------------------------------------------------------------ name / addr ---


def name_exprs(col: str = "_name_ascii"):
    e = pl.col(col).str.to_lowercase()
    # web-domain style names: "privatelaxmiimpex.com" -> "privatelaxmiimpex"
    e = e.str.replace_all(r"\.(com|net|org|in|co|io|biz|fr|us)\b", " ")
    # ids / phone numbers appended as noise: "(ID: 4347)", "#87378", "- 4313998890"
    e = e.str.replace_all(r"\(?\bid\s*:?\s*\d+\)?", " ").str.replace_all(r"#\s*\d+", " ")
    e = e.str.replace_all(r"\b\d{6,}\b", " ")
    # leetspeak zeros inside words: 0rban -> orban (names only)
    e = e.str.replace_all(r"([a-z])0", "${1}o").str.replace_all(r"0([a-z])", "o${1}")
    # dotted abbreviations: l.l.c. -> llc, p.c. -> pc
    e = e.str.replace_all(r"\b([a-z])\.([a-z])\.(?:([a-z])\.)?", "${1}${2}${3}")
    norm = _base_clean(e)
    return norm


def skeleton_expr(expr: pl.Expr) -> pl.Expr:
    """Consonant skeleton: collapses transliteration / spelling variants.

    'prime infrastructure' -> 'prm nfrstrktr'; 'praim imphrastrkcr' -> 'prm mfrstrkkr'
    """
    e = expr
    for a, b in [("ph", "f"), ("sh", "s"), ("kh", "k"), ("gh", "g"), ("bh", "b"),
                 ("dh", "d"), ("th", "t"), ("jh", "j"), ("ch", "c"), ("ck", "k"),
                 ("q", "k"), ("c", "k"), ("z", "s"), ("x", "ks"), ("w", "v")]:
        e = e.str.replace_all(a, b, literal=True)
    e = e.str.replace_all(r"[aeiouyh0-9]", "")
    # repeated-char collapse needs backrefs (unsupported by polars regex): see _dedupe_chars
    return _squash(e)


def _dedupe_chars(s: pl.Series) -> pl.Series:
    """Collapse runs of the same character ('mfrstrkkr' -> 'mfrstrkr')."""
    import re
    rx = re.compile(r"(.)\1+")
    uniq = s.unique()
    mapping = dict(zip(uniq.to_list(), (rx.sub(r"\1", u) for u in uniq.to_list())))
    return s.replace(mapping)


def _merge_letter_runs(s: pl.Series) -> pl.Series:
    """Join runs of single-letter tokens: 'c i t cly' -> 'cit cly', 'm s raj' -> 'ms raj'.

    'C.I.T.', 'C I T' and 'CIT' then give the same token. Needs a lookahead (unsupported by
    polars regex), so Python `re` runs on the unique affected values only.
    """
    import re
    rx = re.compile(r"\b([a-z]) (?=[a-z]\b)")
    s = s.fill_null("")
    uniq = s.filter(s.str.contains(r"\b[a-z] [a-z]\b")).unique()
    if len(uniq) == 0:
        return s
    return s.replace(dict(zip(uniq.to_list(), (rx.sub(r"\1", u) for u in uniq.to_list()))))


def addr_exprs(col: str = "_addr_ascii"):
    """Cleaning only; state names and street words are canonicalised later in normalize_frame."""
    e = pl.col(col).str.to_lowercase()
    e = e.str.replace_all(r"#", " ").str.replace_all(r"\b(\d+)(st|nd|rd|th)\b", "${1}")
    norm = _base_clean(e)
    norm = norm.str.replace_all(r"\b0+(\d)", "${1}")  # 001712 -> 1712
    return norm


def _replace_phrases(expr: pl.Expr, mapping: dict) -> pl.Expr:
    """Multi-word phrase -> token replacement on word boundaries."""
    multi = {k: v for k, v in mapping.items() if " " in k}
    for k, v in sorted(multi.items(), key=lambda kv: -len(kv[0])):
        expr = expr.str.replace_all(rf"\b{k}\b", v)
    single = {k: v for k, v in mapping.items() if " " not in k}
    return _map_tokens(expr, single)


def normalize_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Add normalised columns to a source frame (entity_id, business_name, business_address, country)."""
    df = df.with_columns(
        transliterate(df["business_name"]).alias("_name_ascii"),
        transliterate(df["business_address"]).alias("_addr_ascii"),
    )
    df = df.with_columns(name_exprs().alias("name_norm"), addr_exprs().alias("_addr0"))
    df = df.with_columns(_merge_letter_runs(df["name_norm"]).alias("name_norm"))
    df = df.with_columns(
        _squash(_drop_tokens(pl.col("name_norm"), LEGAL_TOKENS)).alias("name_core"),
        _squash(_drop_tokens(_replace_phrases(pl.col("_addr0"), {**US_STATES, **IN_STATES, **ADDR_CANON}),
                             ADDR_NOISE_TOKENS)).alias("addr_norm"),
    )
    fr = pl.col("country") == "France"
    df = df.with_columns(
        pl.when(fr).then(_squash(_drop_tokens(_replace_phrases(pl.col("addr_norm"), FR_ADMIN), FR_ADDR_DROP)))
          .otherwise(pl.col("addr_norm")).alias("addr_norm"))
    # after canonicalisation, so 'north west' (-> 'n w') and 'N.W.' both end up as 'nw'
    df = df.with_columns(_merge_letter_runs(df["addr_norm"]).alias("addr_norm"))
    # empty core (name was only legal tokens) -> fall back to full normalised name
    df = df.with_columns(
        pl.when(pl.col("name_core") == "").then(pl.col("name_norm"))
          .otherwise(pl.col("name_core")).alias("name_core"),
        pl.col("addr_norm").str.extract_all(r"\b\d+\b").list.join(" ").alias("addr_num"),
    )
    df = df.with_columns(skeleton_expr(pl.col("name_core")).alias("name_skel"))
    df = df.with_columns(_dedupe_chars(df["name_skel"]).alias("name_skel"))
    return df.drop("_name_ascii", "_addr_ascii", "_addr0")
