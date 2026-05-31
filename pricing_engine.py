
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from bam_data import interpolate_zero_rate, interpolate_zero_coupon_rate, bootstrap_zero_coupon_curve, round_rate_percent_decimals


FREQ_MAP = {"Annuelle": 1, "Semestrielle": 2, "Trimestrielle": 4, "Mensuelle": 12}


def frequency_to_int(value: Any, default: int = 1) -> int:
    """Convertit une fréquence Maroclear/app en nombre de périodes par an.

    Gère les libellés français/anglais et les valeurs numériques pour éviter
    qu'une obligation coupon semestriel / amortissement annuel soit amortie
    à chaque coupon par erreur.
    """
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return int(default)
    except Exception:
        pass
    if isinstance(value, (int, float, np.number)):
        try:
            v = int(round(float(value)))
            if v in (1, 2, 4, 12):
                return v
        except Exception:
            pass
    raw = str(value or "").strip()
    if raw in FREQ_MAP:
        return FREQ_MAP[raw]
    txt = "".join(c for c in unicodedata.normalize("NFKD", raw.lower()) if not unicodedata.combining(c))
    txt = txt.replace("_", " ").replace("-", " ").replace("/", " ")
    # Codes Maroclear / ISO fréquents. Important pour ne pas confondre
    # coupon semestriel et amortissement annuel lorsque AMORTFREQ=ANLY.
    code = txt.replace(" ", "")
    code_map = {
        "anly": 1, "annual": 1, "annuel": 1, "annuelle": 1, "yearly": 1, "yrly": 1, "1y": 1,
        "hfly": 2, "semiannual": 2, "semiannualy": 2, "semestriel": 2, "semestrielle": 2, "halfyearly": 2, "2y": 2,
        "qtly": 4, "quarterly": 4, "trimestriel": 4, "trimestrielle": 4, "4y": 4,
        "mnth": 12, "monthly": 12, "mensuel": 12, "mensuelle": 12, "12y": 12,
    }
    if code in code_map:
        return code_map[code]
    # Certains exports utilisent des abréviations de 4 lettres collées à d'autres caractères.
    if code.startswith("anly"):
        return 1
    if code.startswith("hfly") or code.startswith("semi"):
        return 2
    if code.startswith("qtly") or code.startswith("quart"):
        return 4
    if code.startswith("mnth") or code.startswith("month"):
        return 12
    digits = "".join(ch for ch in txt if ch.isdigit())
    if digits:
        try:
            v = int(digits)
            if v in (1, 2, 4, 12):
                return v
        except Exception:
            pass
    if any(k in txt for k in ["mens", "month"]):
        return 12
    if any(k in txt for k in ["trim", "quarter"]):
        return 4
    if any(k in txt for k in ["semes", "semi", "half"]):
        return 2
    if any(k in txt for k in ["ann", "year", "yr"]):
        return 1
    return int(default)


@dataclass
class BondInputs:
    id: str
    emetteur: str
    type: str
    valuation_date: date
    settlement_date: date
    issue_date: date
    maturity_date: date
    accrual_start_date: date
    first_coupon_date: Optional[date]
    manual_previous_coupon_date: Optional[date]
    manual_next_coupon_date: Optional[date]
    maroclear_coupon_dates: List[date]
    coupon_schedule_mode: str
    allow_long_coupon_contractual: bool
    nature_ligne: str
    structure_flux_confirmee: bool
    variable_projection_mode: str
    reset_frequency: int
    last_fixing_date: Optional[date]
    next_fixing_date: Optional[date]
    nominal: float
    capital_restant_du_manuel: float
    quantity: float
    coupon_rate: float
    frequency: int
    amortization_frequency: int
    margin_bps: float
    spread_bps: float
    spread_credit_bps: float
    spread_liquidite_bps: float
    spread_subordination_bps: float
    spread_specifique_bps: float
    ajustement_marche_bps: float
    tax_rate: float
    day_count_coupon: str
    day_count_discount: str
    compounding: str
    interpolation_method: str
    bootstrap_method_zc: str
    amortissable_curve_type: str
    round_interpolated_rate: bool
    pricing_mode: str
    manual_ytm_rate: float
    use_market_price: bool
    market_clean_price_pct: float
    variable_ref_mode: str
    variable_coupon_enabled: bool
    manual_ref_rate: float
    current_coupon_rate: Optional[float]
    ref_tenor_days: int
    amortization_mode: str
    grace_period_years: float
    grace_start_basis: str
    option_value_pct: float
    stock_price: float
    conversion_price: float
    conversion_ratio_manual: float
    extra_option_time_value_pct: float


def as_date(x: Any, default: Optional[date] = None) -> date:
    if default is None:
        default = date.today()
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    try:
        s = str(x).strip()
        # Streamlit and saved portfolios use ISO format YYYY-MM-DD.
        # Avoid pandas dayfirst=True ambiguity where 2026-09-01 can be read incorrectly.
        if re.match(r"^\d{4}-\d{2}-\d{2}", s):
            ts = pd.to_datetime(s[:10], format="%Y-%m-%d", errors="coerce")
        else:
            ts = pd.to_datetime(s, dayfirst=True, errors="coerce")
        if pd.isna(ts):
            return default
        return ts.date()
    except Exception:
        return default


def as_optional_date(x: Any) -> Optional[date]:
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    s = str(x).strip()
    if s in ["", "None", "nan", "NaT", "-"]:
        return None
    try:
        if re.match(r"^\d{4}-\d{2}-\d{2}", s):
            ts = pd.to_datetime(s[:10], format="%Y-%m-%d", errors="coerce")
        else:
            ts = pd.to_datetime(s, dayfirst=True, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.date()
    except Exception:
        return None


def get_float(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = d.get(key, default)
        if pd.isna(v):
            return default
        return float(v)
    except Exception:
        return default


def parse_bool(value: Any, default: bool = False) -> bool:
    """Booléen robuste pour imports CSV/Excel/UI.

    En Python, bool("False") == True. Sans ce parseur, les anciens
    portefeuilles ou imports CSV peuvent réactiver à tort des flags comme
    amortissable_variable, utiliser_prix_marche ou structure_flux_confirmee.
    """
    try:
        if value is None or pd.isna(value):
            return bool(default)
    except Exception:
        if value is None:
            return bool(default)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.number)):
        try:
            if pd.isna(value):
                return bool(default)
            return float(value) != 0.0
        except Exception:
            return bool(default)
    txt = str(value).strip().lower()
    txt = ''.join(c for c in unicodedata.normalize('NFKD', txt) if not unicodedata.combining(c))
    if txt in {'true', 'vrai', 'yes', 'oui', 'y', 'o', '1', 'x', 'checked'}:
        return True
    if txt in {'false', 'faux', 'no', 'non', 'n', '0', '', 'nan', 'none', 'nat', '-'}:
        return False
    return bool(default)


def parse_date_list_pipe(x: Any) -> List[date]:
    if x is None:
        return []
    try:
        if pd.isna(x):
            return []
    except Exception:
        pass
    if isinstance(x, (list, tuple, set)):
        raw = list(x)
    else:
        raw = str(x).replace(",", "|").split("|")
    out = []
    for item in raw:
        d = as_optional_date(item)
        if d is not None:
            out.append(d)
    return sorted(set(out))


def dict_to_inputs(b: Dict[str, Any], global_settings: Dict[str, Any]) -> BondInputs:
    coupon_fixed = get_float(b, "coupon_courant_fixe_pct", 0.0)
    bond_type = str(b.get("type", "Obligation à taux fixe in fine"))
    type_taux_mcl = str(b.get("type_taux_maroclear", b.get("interest_type", "")) or "").strip().upper()
    coupon_rate_pct_raw = get_float(b, "taux_coupon_pct", 0.0)
    # V27.2 : verrou fort pour TOUS les amortissables.
    # Les champs UI de taux variable peuvent exister dans une fiche amortissable fixe
    # (coupon_courant_fixe_pct, taux_ref_manuel_pct, marge_bps, table de taux).
    # Ils ne doivent jamais transformer un amortissable fixe en coupon variable.
    # Un amortissable devient variable uniquement si un signal explicite existe :
    # - type app variable,
    # - type taux Maroclear flottant/variable,
    # - flag utilisateur/import : amortissable_variable ou coupon_variable_actif.
    # V28 : protection anti-contamination des anciens portefeuilles.
    # Dans V27/V27.1, un bouton pouvait écrire amortissable_variable=True sur
    # des amortissables FIXD. Si Maroclear indique FIXD, on force le titre en
    # coupon fixe et on ignore les anciens flags contaminés.
    variable_type_codes = {"FLTG", "FLOT", "VAR", "FLRT", "VRBL", "TVAR", "REVI", "REVS"}
    fixed_type_codes = {"FIXD", "FIX", "TFIX", "FIXE"}
    user_variable_flag = parse_bool(b.get("amortissable_variable", False)) or parse_bool(b.get("coupon_variable_actif", False))
    if bond_type == "Obligation à taux révisable / variable":
        explicit_variable_coupon = True
    elif type_taux_mcl in fixed_type_codes:
        explicit_variable_coupon = False
    elif type_taux_mcl in variable_type_codes:
        explicit_variable_coupon = True
    else:
        # Sans code Maroclear fiable, on respecte le flag utilisateur.
        explicit_variable_coupon = user_variable_flag
    coupon_freq = frequency_to_int(b.get("frequence", "Annuelle"), 1)
    amort_freq = frequency_to_int(
        b.get("frequence_amortissement", b.get("frequence_amort_maroclear", b.get("frequence", "Annuelle"))),
        coupon_freq,
    )
    # V24 : pour les amortissables, la période de grâce démarre toujours à l'émission.
    # Les anciens fichiers qui contiennent encore debut_grace=Date de jouissance sont migrés ici.
    grace_basis = "Date d'émission" if bond_type == "Obligation amortissable" else str(b.get("debut_grace", "Date de jouissance"))
    return BondInputs(
        id=str(b.get("id", "")),
        emetteur=str(b.get("emetteur", "")),
        type=bond_type,
        valuation_date=as_date(global_settings.get("valuation_date")),
        settlement_date=as_date(global_settings.get("settlement_date")),
        issue_date=as_date(b.get("date_emission")),
        maturity_date=as_date(b.get("date_echeance")),
        accrual_start_date=as_date(b.get("date_jouissance", b.get("date_emission")), as_date(b.get("date_emission"))),
        first_coupon_date=as_optional_date(b.get("date_premier_coupon")),
        manual_previous_coupon_date=as_optional_date(b.get("date_coupon_precedent")),
        manual_next_coupon_date=as_optional_date(b.get("date_prochain_coupon")),
        maroclear_coupon_dates=parse_date_list_pipe(b.get("maroclear_coupon_dates", "")),
        coupon_schedule_mode=str(b.get("mode_calendrier_coupon", "Depuis échéance vers arrière")),
        allow_long_coupon_contractual=parse_bool(b.get("autoriser_coupon_long_contractuel", False)),
        nature_ligne=str(b.get("nature_ligne", "Ligne normale")),
        structure_flux_confirmee=parse_bool(b.get("structure_flux_confirmee", False)),
        variable_projection_mode=str(b.get("mode_projection_variable", "Coupon courant fixé puis projection courbe")),
        reset_frequency=frequency_to_int(b.get("frequence_reset", b.get("frequence", "Annuelle")), coupon_freq),
        last_fixing_date=as_optional_date(b.get("date_dernier_fixing")),
        next_fixing_date=as_optional_date(b.get("date_prochain_fixing")),
        nominal=get_float(b, "nominal_utilise", get_float(b, "nominal", 0.0)),
        capital_restant_du_manuel=get_float(b, "capital_restant_du_manuel", 0.0),
        quantity=get_float(b, "quantite", 0.0),
        coupon_rate=get_float(b, "taux_coupon_pct", 0.0) / 100.0,
        frequency=coupon_freq,
        amortization_frequency=amort_freq if bond_type == "Obligation amortissable" else coupon_freq,
        margin_bps=get_float(b, "marge_bps", 0.0),
        spread_bps=get_float(b, "spread_bps", (get_float(b, "spread_credit_bps", 0.0) + get_float(b, "spread_liquidite_bps", 0.0) + get_float(b, "spread_subordination_bps", 0.0) + get_float(b, "spread_specifique_bps", 0.0) + get_float(b, "ajustement_marche_bps", 0.0))),
        spread_credit_bps=get_float(b, "spread_credit_bps", 0.0),
        spread_liquidite_bps=get_float(b, "spread_liquidite_bps", 0.0),
        spread_subordination_bps=get_float(b, "spread_subordination_bps", 0.0),
        spread_specifique_bps=get_float(b, "spread_specifique_bps", 0.0),
        ajustement_marche_bps=get_float(b, "ajustement_marche_bps", 0.0),
        tax_rate=get_float(b, "tax_pct", 0.0) / 100.0,
        day_count_coupon=str(b.get("base_coupon", "ACT/365")),
        day_count_discount=str(b.get("base_actualisation", "ACT/365")),
        compounding=str(b.get("mode_actualisation", "Actuarielle annuelle")),
        interpolation_method=str(b.get("interpolation", "Taux linéaire")),
        bootstrap_method_zc=str(b.get("methode_bootstrap_zc", "forward")),
        amortissable_curve_type=normalize_amortissable_curve_type(b.get("type_courbe_amortissable", b.get("courbe_amortissable_mode", "Bootstrap ZC"))),
        round_interpolated_rate=parse_bool(global_settings.get("round_interpolated_rate", True), True),
        pricing_mode=str(b.get("mode_pricing", "Courbe BAM / AMMC")),
        manual_ytm_rate=get_float(b, "taux_ytm_fourni_pct", 0.0) / 100.0,
        use_market_price=parse_bool(b.get("utiliser_prix_marche", False)),
        market_clean_price_pct=get_float(b, "prix_clean_marche_pct", np.nan) / 100.0,
        variable_ref_mode=str(b.get("mode_ref_variable", "Courbe BAM interpolée")),
        variable_coupon_enabled=explicit_variable_coupon,
        # V27.2 : ignorer les champs FRN par défaut pour les amortissables/fixes.
        # Avant, taux_ref_manuel_pct=2.50 ou coupon_courant_fixe_pct=3.59 suffisait
        # à basculer ONCF en coupon variable, ce qui écrasait le coupon fixe 3,59%
        # par un taux BAM court ~2,36% et sous-valorisait le titre vers 76/77k.
        manual_ref_rate=(get_float(b, "taux_ref_manuel_pct", 0.0) / 100.0 if explicit_variable_coupon else 0.0),
        current_coupon_rate=(coupon_fixed / 100.0 if explicit_variable_coupon and coupon_fixed > 0 else None),
        ref_tenor_days=int(get_float(b, "tenor_ref_jours", 364)),
        amortization_mode=str(b.get("mode_amortissement", "Amortissement constant")),
        grace_period_years=get_float(b, "periode_grace_annees", 0.0),
        grace_start_basis=grace_basis,
        option_value_pct=get_float(b, "valeur_option_pct", 0.0) / 100.0,
        stock_price=get_float(b, "prix_action", 0.0),
        conversion_price=get_float(b, "prix_conversion", 0.0),
        conversion_ratio_manual=get_float(b, "ratio_conversion_manuel", 0.0),
        extra_option_time_value_pct=get_float(b, "valeur_temps_option_pct", 0.0) / 100.0,
    )


def year_fraction_act_act_isda(start: date, end: date) -> float:
    """
    ACT/ACT ISDA multi-années :
    somme par année civile de jours_effectifs / jours_de_l_année.
    Utilisé comme fallback ACT/ACT lorsque les bornes de période coupon ne sont pas connues.
    """
    if end <= start:
        return 0.0
    total = 0.0
    current = start
    while current < end:
        next_year = date(current.year + 1, 1, 1)
        segment_end = min(end, next_year)
        denom = 366.0 if is_leap_year(current.year) else 365.0
        total += (segment_end - current).days / denom
        current = segment_end
    return total


def year_fraction(
    start: date,
    end: date,
    basis: str = "ACT/365",
    frequency: Optional[int] = None,
    period_start: Optional[date] = None,
    period_end: Optional[date] = None,
) -> float:
    if end <= start:
        return 0.0
    if basis == "ACT/365":
        return (end - start).days / 365.0
    if basis == "ACT/360":
        return (end - start).days / 360.0
    if basis == "ACT/ACT":
        # ACT/ACT ICMA pour les intérêts courus lorsque les bornes de période coupon sont connues.
        if frequency and period_start and period_end and period_end > period_start:
            return (end - start).days / ((period_end - period_start).days * float(frequency))
        # ACT/ACT ISDA multi-années pour le DCF classique / fallback discount.
        return year_fraction_act_act_isda(start, end)
    if basis in ["30/360", "BOND BASIS"]:
        d1 = min(start.day, 30)
        d2 = end.day
        if d1 == 30 and d2 == 31:
            d2 = 30
        return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360.0
    return (end - start).days / 365.0


def effective_discount_basis(inputs: Any) -> str:
    """Base de temps réellement utilisée pour l'actualisation.

    La courbe ZC reconstituée dans bam_data.py est bootstrappée en ACT/365.
    Pour éviter un mélange silencieux ACT/365 vs ACT/ACT ISDA sur les titres
    valorisés par DCF pur / ZC, on aligne les exposants de discount sur ACT/365
    lorsque l'utilisateur a choisi ACT/ACT pour les familles concernées.
    Les formules AMMC in fine conservent leur propre base réglementaire.
    """
    basis = str(getattr(inputs, "day_count_discount", "ACT/365") or "ACT/365")
    if basis == "ACT/ACT":
        btype = str(getattr(inputs, "type", "") or "")
        dcf_zc_types = {
            "Obligation amortissable",
            "Obligation à taux révisable / variable",
            "Obligation perpétuelle",
            "Obligation subordonnée",
        }
        if btype in dcf_zc_types:
            return "ACT/365"
    return basis


def discount_year_fraction(inputs: Any, start: date, end: date) -> float:
    return year_fraction(start, end, effective_discount_basis(inputs))


def is_leap_year(y: int) -> bool:
    return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)


def discount_factor(rate: float, t: float, compounding: str = "Actuarielle annuelle") -> float:
    if t <= 0:
        return 1.0
    if compounding == "Simple":
        return 1.0 / (1.0 + rate * t)
    if compounding == "Continue":
        return math.exp(-rate * t)
    return (1.0 + rate) ** (-t)



def coupon_months(frequency: int) -> int:
    return int(12 / max(1, int(frequency)))


def generate_schedule(issue_date: date, maturity_date: date, frequency: int) -> List[date]:
    if maturity_date <= issue_date:
        return [maturity_date]
    months = coupon_months(frequency)
    dates = []
    d = maturity_date
    while d > issue_date:
        dates.append(d)
        d = d - relativedelta(months=months)
    return sorted(set(dates))


def is_long_coupon_period(inputs: BondInputs, start_date: date, end_date: date, threshold: float = 1.10) -> bool:
    """
    Détection en jours calendaires, pas seulement via yf_coupon.
    Avec ACT/ACT ICMA, un coupon long peut avoir yf=1 si on utilise la période longue
    comme dénominateur ; la détection doit donc se faire sur la durée réelle.
    """
    if end_date <= start_date:
        return False
    normal_days = 365.0 / max(int(getattr(inputs, "frequency", 1) or 1), 1)
    return (end_date - start_date).days > normal_days * threshold


def insert_regular_intermediate_coupons(start_date: date, first_coupon: date, months: int) -> List[date]:
    """Insère des dates intermédiaires régulières entre la jouissance et le premier coupon annoncé."""
    out = []
    d = start_date + relativedelta(months=months)
    while d < first_coupon:
        out.append(d)
        d = d + relativedelta(months=months)
    return out


def first_maroclear_coupon_date(inputs: BondInputs) -> Optional[date]:
    """Première date de coupon officielle disponible dans le référentiel Maroclear."""
    dates = sorted([
        d for d in getattr(inputs, "maroclear_coupon_dates", []) or []
        if d is not None and inputs.issue_date <= d <= inputs.maturity_date
    ])
    return dates[0] if dates else None


def has_maroclear_first_coupon_long(inputs: BondInputs, threshold: float = 1.10) -> bool:
    """
    Détection V17 :
    si le premier CouponPayDate Maroclear est après la date de règlement
    ET que l'écart D1c - DEm dépasse une période normale × seuil,
    on considère qu'il s'agit d'un premier coupon long / ligne postérieure.
    """
    try:
        first = first_maroclear_coupon_date(inputs)
        if first is None:
            return False
        if inputs.settlement_date >= first:
            return False
        normal_days = normal_coupon_period_days(inputs)
        return (first - inputs.issue_date).days > normal_days * threshold
    except Exception:
        return False


def generate_coupon_schedule(inputs: BondInputs) -> List[date]:
    start = inputs.accrual_start_date or inputs.issue_date
    maturity = inputs.maturity_date
    freq = max(1, int(inputs.frequency))
    months = coupon_months(freq)

    if maturity <= start:
        return [maturity]

    mode = inputs.coupon_schedule_mode or "Depuis échéance vers arrière"
    dates = []

    # V17 : calendrier exact issu de Maroclear CouponPayDate.
    # Si le premier CouponPayDate officiel est un coupon long avant son détachement,
    # on NE rétro-propage PAS un faux coupon précédent (ex. 18/06/2025).
    # Sinon, on reconstruit le coupon précédent pour calculer les IC.
    if getattr(inputs, "maroclear_coupon_dates", None):
        dates = [d for d in inputs.maroclear_coupon_dates if start <= d <= maturity]
        if dates:
            first = min(dates)
            if not has_maroclear_first_coupon_long(inputs):
                d = first - relativedelta(months=months)
                while d > start:
                    dates.append(d)
                    d = d - relativedelta(months=months)
            # V28 : si Maroclear ne fournit qu'une partie des CouponPayDate
            # (ex. une seule prochaine date), ne pas sauter directement à la maturité.
            # On complète le calendrier coupon régulier vers l'avant jusqu'à l'échéance.
            last = max(dates)
            d = last + relativedelta(months=months)
            while d < maturity:
                dates.append(d)
                d = d + relativedelta(months=months)
            # On garde la maturité si elle n'est pas explicitement dans le REP.
            if maturity not in dates:
                dates.append(maturity)

    elif mode == "Depuis premier coupon vers avant" and inputs.first_coupon_date is not None and inputs.first_coupon_date > start:
        # V14.2 : si le premier coupon est anormalement long et non confirmé contractuellement,
        # on insère des dates intermédiaires régulières pour éviter un yf_coupon artificiellement > période normale.
        if (
            not inputs.allow_long_coupon_contractual
            and is_long_coupon_period(inputs, start, inputs.first_coupon_date, threshold=1.10)
        ):
            dates.extend(insert_regular_intermediate_coupons(start, inputs.first_coupon_date, months))
        d = inputs.first_coupon_date
        while d < maturity:
            dates.append(d)
            d = d + relativedelta(months=months)
        if not dates or dates[-1] != maturity:
            dates.append(maturity)

    elif mode == "Coupons précédent/prochain saisis" and inputs.manual_next_coupon_date is not None:
        if inputs.manual_previous_coupon_date is not None:
            dates.append(inputs.manual_previous_coupon_date)
        d = inputs.manual_next_coupon_date
        while d < maturity:
            dates.append(d)
            d = d + relativedelta(months=months)
        if not dates or dates[-1] != maturity:
            dates.append(maturity)

    else:
        dates = generate_schedule(start, maturity, freq)

    cleaned = []
    for d in sorted(set(dates)):
        if d >= start and d <= maturity:
            cleaned.append(d)
    if maturity not in cleaned:
        cleaned.append(maturity)
    return sorted(set(cleaned))


def amortization_payment_dates(inputs: BondInputs, coupon_schedule: List[date]) -> List[date]:
    """
    V20.1 CLEAN : dates contractuelles de remboursement du principal.

    Règle importante :
    - CouponPayDate donne les dates de paiement.
    - Pour l'amortissement constant, on doit connaître toutes les dates de principal
      de la vie du titre, pas seulement les dates futures.
    - Si Maroclear ne transmet que les dates futures (cas observé sur certaines lignes
      résiduelles), on rétro-propage le calendrier régulier uniquement si le premier
      CouponPayDate transmis est très loin du début économique (> 1,5 période).
    - On évite toujours de créer une date de remboursement égale à la date d'émission
      ou à la date de jouissance.
    """
    if inputs.type != "Obligation amortissable":
        return []

    maturity = inputs.maturity_date
    coupon_freq = max(1, int(inputs.frequency))
    amort_freq = max(1, int(getattr(inputs, "amortization_frequency", coupon_freq) or coupon_freq))
    months = coupon_months(amort_freq)
    start = inputs.accrual_start_date or inputs.issue_date
    normal_days = 365.0 / max(amort_freq, 1)

    def regular_forward(first_date: date) -> List[date]:
        out = []
        d = first_date
        guard = 0
        while d < maturity and guard < 1000:
            if d > start:
                out.append(d)
            d = d + relativedelta(months=months)
            guard += 1
        if maturity > start and maturity not in out:
            out.append(maturity)
        return sorted(set(out))

    def regular_backward_from_maturity() -> List[date]:
        out = []
        d = maturity
        guard = 0
        while d > start and guard < 1000:
            out.append(d)
            d = d - relativedelta(months=months)
            guard += 1
        return sorted(set(out))

    # Si la fréquence d'amortissement diffère de la fréquence coupon, on ne doit pas
    # amortir à chaque coupon. On génère les dates de principal selon la fréquence
    # d'amortissement, alignées sur l'échéance contractuelle.
    if amort_freq != coupon_freq:
        return regular_backward_from_maturity()

    dates = []
    deferred_auto = str(getattr(inputs, "amortization_mode", "")) == "Différé automatique Maroclear"
    if getattr(inputs, "maroclear_coupon_dates", None):
        dates = sorted({d for d in inputs.maroclear_coupon_dates if start < d <= maturity})
        if dates:
            first = min(dates)

            # V25 : en mode Différé automatique Maroclear, les dates Maroclear
            # représentent le calendrier de principal communiqué. Une longue
            # période sans remboursement peut être une vraie période de grâce ;
            # il ne faut donc jamais rétro-propager des dates passées artificielles.
            # Pour les autres modes, on conserve le backfill historique afin de
            # reconstruire un calendrier complet quand Maroclear ne transmet que
            # les dates futures résiduelles.
            gap_days = (first - start).days
            if (not deferred_auto) and gap_days > normal_days * 1.50:
                d = first - relativedelta(months=months)
                while d > start:
                    dates.append(d)
                    d = d - relativedelta(months=months)

            # V28 : pour les modes non différé-auto, si Maroclear ne fournit
            # qu'une partie du calendrier, compléter aussi vers l'avant. Sans ça,
            # une liste contenant seulement le prochain CouponPayDate produisait
            # un amortissement quasi in-fine jusqu'à la maturité.
            if not deferred_auto and dates:
                last = max(dates)
                d = last + relativedelta(months=months)
                while d < maturity:
                    dates.append(d)
                    d = d + relativedelta(months=months)
            if maturity not in dates and maturity > start:
                dates.append(maturity)
            return sorted(set(dates))

    # Si la liste Maroclear a été perdue mais la première date officielle a été gardée.
    if inputs.first_coupon_date is not None and inputs.first_coupon_date <= maturity:
        first = inputs.first_coupon_date
        dates = regular_forward(first)
        gap_days = (first - start).days
        if (not deferred_auto) and gap_days > normal_days * 1.50:
            d = first - relativedelta(months=months)
            while d > start:
                dates.append(d)
                d = d - relativedelta(months=months)
        return sorted(set(dates))

    # Fallback manuel : calendrier coupon complet.
    dates = sorted({d for d in coupon_schedule if start < d <= maturity})
    if not dates and maturity > inputs.settlement_date:
        dates = [maturity]
    return dates


def grace_end_date(inputs: BondInputs) -> date:
    """Date de fin de période de grâce pour les amortissables.

    V24 : pour une obligation amortissable, le départ de grâce est forcé
    à la date d'émission afin d'éviter un biais silencieux sur les anciens
    portefeuilles où debut_grace pouvait rester sur Date de jouissance.
    """
    years = max(0.0, float(getattr(inputs, "grace_period_years", 0.0) or 0.0))
    if getattr(inputs, "type", "") == "Obligation amortissable":
        start = inputs.issue_date
    else:
        basis = str(getattr(inputs, "grace_start_basis", "Date de jouissance") or "Date de jouissance")
        start = inputs.issue_date if "émission" in basis.lower() or "emission" in basis.lower() else (inputs.accrual_start_date or inputs.issue_date)
    full_years = int(math.floor(years))
    months = int(round((years - full_years) * 12))
    return start + relativedelta(years=full_years, months=months)


def amortization_constant_state(inputs: BondInputs, coupon_schedule: List[date]) -> Dict[str, Any]:
    """
    V20.1 CLEAN : état pour amortissement constant.

    Deux cas strictement séparés :
    1) CRD manuel / NEWPARVALUE confirmé :
       - on part de ce capital courant ;
       - on l'amortit sur les dates futures après grâce.
    2) Pas de CRD confirmé :
       - on reconstruit le CRD depuis le nominal initial et toutes les dates
         d'amortissement de la vie du titre ;
       - les remboursements passés sont déduits ;
       - la période de grâce bloque uniquement les remboursements de principal.
    """
    all_dates = amortization_payment_dates(inputs, coupon_schedule)
    g_end = grace_end_date(inputs)
    principal_dates_all = sorted([d for d in all_dates if d > g_end and d <= inputs.maturity_date])

    # Si la grâce couvre toute la vie ou si aucune date n'est trouvée, remboursement final.
    if not principal_dates_all and inputs.maturity_date > inputs.settlement_date:
        principal_dates_all = [inputs.maturity_date]

    future_dates = [d for d in principal_dates_all if d > inputs.settlement_date]
    if not future_dates and inputs.maturity_date > inputs.settlement_date:
        future_dates = [inputs.maturity_date]

    total = max(len(principal_dates_all), 1)
    past = len([d for d in principal_dates_all if d <= inputs.settlement_date])
    future = max(len(future_dates), 1)

    crd_manual = 0.0
    try:
        crd_manual = float(inputs.capital_restant_du_manuel or 0.0)
    except Exception:
        crd_manual = 0.0

    if crd_manual > 0:
        outstanding = max(0.0, crd_manual)
        amort = outstanding / max(future, 1)
        mode_crd = "CRD manuel / NEWPARVALUE confirmé"
        past_used = 0
    else:
        amort_total = float(inputs.nominal) / max(total, 1)
        outstanding = max(0.0, float(inputs.nominal) - amort_total * past)
        amort = amort_total
        mode_crd = "Reconstruit depuis nominal initial"
        past_used = past

    return {
        "dates": future_dates,
        "dates_set": set(future_dates),
        "all_dates": principal_dates_all,
        "total": total,
        "past": past_used,
        "future": future,
        "amort": amort,
        "outstanding": outstanding,
        "grace_end": g_end,
        "crd_mode": mode_crd,
    }



def amortization_annuity_state(inputs: BondInputs, coupon_schedule: List[date]) -> Dict[str, Any]:
    """Etat du CRD pour les obligations à annuités constantes.

    Contrairement à l'amortissement constant, le capital restant dû ne peut pas
    être obtenu par N - k*(N/n). Il faut rejouer les annuités passées :
    annuité = CRD0*r/(1-(1+r)^-n), principal_k = annuité - intérêt_k.
    """
    all_dates = amortization_payment_dates(inputs, coupon_schedule)
    g_end = grace_end_date(inputs)
    principal_dates_all = sorted([d for d in all_dates if d > g_end and d <= inputs.maturity_date])
    if not principal_dates_all and inputs.maturity_date > inputs.settlement_date:
        principal_dates_all = [inputs.maturity_date]
    future_dates = [d for d in principal_dates_all if d > inputs.settlement_date]
    if not future_dates and inputs.maturity_date > inputs.settlement_date:
        future_dates = [inputs.maturity_date]

    total = max(len(principal_dates_all), 1)
    past_dates = [d for d in principal_dates_all if d <= inputs.settlement_date]
    future = max(len(future_dates), 1)
    pay_freq = max(1, int(getattr(inputs, "amortization_frequency", inputs.frequency) or inputs.frequency or 1))
    period_rate = float(inputs.coupon_rate) / float(pay_freq)

    def annuity_payment(capital: float, periods: int) -> float:
        periods = max(int(periods), 1)
        if abs(period_rate) < 1e-12:
            return float(capital) / periods
        return float(capital) * period_rate / (1.0 - (1.0 + period_rate) ** (-periods))

    crd_manual = 0.0
    try:
        crd_manual = float(inputs.capital_restant_du_manuel or 0.0)
    except Exception:
        crd_manual = 0.0

    if crd_manual > 0:
        outstanding = max(0.0, crd_manual)
        payment = annuity_payment(outstanding, future)
        mode_crd = "CRD manuel / NEWPARVALUE confirmé"
        past_used = 0
    else:
        payment = annuity_payment(float(inputs.nominal), total)
        outstanding = float(inputs.nominal)
        for _d in past_dates:
            interest = outstanding * period_rate
            principal = min(max(payment - interest, 0.0), outstanding)
            outstanding = max(0.0, outstanding - principal)
        mode_crd = "Annuités reconstituées depuis nominal initial"
        past_used = len(past_dates)

    return {
        "dates": future_dates,
        "dates_set": set(future_dates),
        "all_dates": principal_dates_all,
        "total": total,
        "past": past_used,
        "future": future,
        "amort": np.nan,
        "annuity_payment": payment,
        "annuity_period_rate": period_rate,
        "outstanding": outstanding,
        "grace_end": g_end,
        "crd_mode": mode_crd,
    }

def get_previous_coupon_date(full_schedule: List[date], pay_date: date, start_date: date) -> date:
    previous_dates = [d for d in full_schedule if d < pay_date]
    return previous_dates[-1] if previous_dates else start_date


def find_coupon_period(schedule: List[date], settlement_date: date, issue_date: date) -> Tuple[date, date]:
    if not schedule:
        return issue_date, settlement_date
    future = [d for d in schedule if d > settlement_date]
    next_coupon = future[0] if future else schedule[-1]
    past = [d for d in schedule if d <= settlement_date]
    last_coupon = past[-1] if past else issue_date
    return last_coupon, next_coupon


def spread_decomposed_bps(inputs: BondInputs) -> float:
    return (
        inputs.spread_credit_bps
        + inputs.spread_liquidite_bps
        + inputs.spread_subordination_bps
        + inputs.spread_specifique_bps
        + inputs.ajustement_marche_bps
    )


def spread_total_bps(inputs: BondInputs) -> float:
    """Spread total utilisé pour le pricing.

    V30 : un spread_bps non nul reste prioritaire. Si un ancien fichier contient
    spread_bps=0 mais des champs décomposés non nuls, on utilise la somme
    décomposée au lieu d'écraser silencieusement le spread à zéro.
    """
    decomp = spread_decomposed_bps(inputs)
    try:
        if not pd.isna(inputs.spread_bps):
            unique = float(inputs.spread_bps)
            if abs(unique) > 1e-12 or abs(decomp) <= 1e-12:
                return unique
            return decomp
    except Exception:
        pass
    return decomp


def spread_conflict_message(inputs: BondInputs) -> str:
    try:
        unique = float(inputs.spread_bps)
    except Exception:
        return ""
    if pd.isna(unique):
        return ""
    decomp = spread_decomposed_bps(inputs)
    if abs(unique) <= 1e-12 and abs(decomp) > 1e-12:
        return "spread_bps=0 et spreads decomposes non nuls : V30 utilise la somme des spreads decomposes."
    if abs(unique) > 1e-12 and abs(decomp) > 1e-12:
        return "Spread unique actif : les champs decomposes sont ignores pour le pricing."
    return ""


def taux_courbe_arrondi_plus_spread(
    zero_rate: float,
    spread_decimal: float = 0.0,
    extra_shift_decimal: float = 0.0,
    round_interpolated_rate: bool = True,
) -> float:
    """
    Convention V32.5 :
    - Si round_interpolated_rate=True :
      1) interpolation du taux courbe ;
      2) troncature du taux courbe à 3 décimales en pourcentage ;
      3) ajout du spread ;
      4) troncature du taux total à 3 décimales en pourcentage.
    - Si round_interpolated_rate=False :
      le taux interpolé brut est utilisé sans modification, puis spread/shift sont ajoutés sans troncature finale.
    """
    if round_interpolated_rate:
        z_arr = round_rate_percent_decimals(zero_rate, 3)
        return round_rate_percent_decimals(z_arr + spread_decimal + extra_shift_decimal, 3)
    return float(zero_rate) + float(spread_decimal) + float(extra_shift_decimal)


def ammc_year_base(ref_date: date) -> int:
    return 366 if is_leap_year(ref_date.year) else 365


def within_365_days(start_date: date, end_date: date) -> bool:
    """
    Seuil AMMC strict de la circulaire 02/04 :
    maturité initiale ou résiduelle inférieure ou égale à 365 jours.
    """
    if end_date < start_date:
        return False
    return (end_date - start_date).days <= 365


def within_one_calendar_year(start_date: date, end_date: date) -> bool:
    """
    Alias conservé pour compatibilité interne.
    V16.2 : la conformité AMMC utilise strictement <= 365 jours.
    """
    return within_365_days(start_date, end_date)


def article_6_3_curve_control(curve: pd.DataFrame, target_days: Optional[int] = None) -> Dict[str, Any]:
    """
    Article 6.3 :
    entre 0 et le premier point observé dans l'intervalle [8, 13] semaines,
    la courbe est plate au taux du premier point.
    Ce contrôle signale si le premier pilier disponible n'est pas dans [56, 91] jours.
    """
    out = {
        "premier_pilier_jours": np.nan,
        "article_6_3_controle": "Non contrôlé",
        "article_6_3_message": "",
        "first_coupon_long_detected": False,
        "first_coupon_long_days": np.nan,
        "first_coupon_long_amount": np.nan,
    }
    try:
        if curve is None or curve.empty or "days_to_maturity" not in curve.columns:
            out["article_6_3_controle"] = "Non contrôlé — days_to_maturity absent"
            return out
        x = pd.to_numeric(curve["days_to_maturity"], errors="coerce").dropna()
        x = x[x > 0].sort_values()
        if x.empty:
            out["article_6_3_controle"] = "Non contrôlé — courbe vide"
            return out
        first_days = float(x.iloc[0])
        out["premier_pilier_jours"] = first_days
        if 56 <= first_days <= 91:
            out["article_6_3_controle"] = "OK"
            out["article_6_3_message"] = "Premier pilier dans l'intervalle [8-13 semaines]."
        else:
            out["article_6_3_controle"] = "Alerte"
            out["article_6_3_message"] = (
                "Premier pilier hors intervalle [8-13 semaines]. "
                "La règle de courbe plate de l'article 6.3 doit être vérifiée sur la source BAM."
            )
        if target_days is not None and target_days <= first_days and out["article_6_3_controle"] == "Alerte":
            out["article_6_3_message"] += " La maturité valorisée est avant le premier pilier disponible."
        return out
    except Exception as e:
        out["article_6_3_controle"] = "Erreur contrôle"
        out["article_6_3_message"] = str(e)
        return out


def is_fixed_infine_type(inputs: BondInputs) -> bool:
    return inputs.type in [
        "Obligation à taux fixe in fine",
        "Obligation subordonnée",
        "Obligation callable simplifiée",
        "Obligation puttable simplifiée",
        "Obligation convertible simplifiée",
    ]


def normal_coupon_period_days(inputs: BondInputs) -> float:
    return 365.0 / max(int(getattr(inputs, "frequency", 1) or 1), 1)


def is_ligne_posterieure_auto(inputs: BondInputs) -> bool:
    """
    Détection automatique :
    - Cas Maroclear : premier CouponPayDate officiel avant son détachement
      et D1c - DEm > période normale × 1,10.
    - Cas saisie manuelle : premier coupon déclaré > période normale × 1,10.
    """
    try:
        if has_maroclear_first_coupon_long(inputs):
            return True
        first = getattr(inputs, "first_coupon_date", None)
        start = getattr(inputs, "accrual_start_date", None) or getattr(inputs, "issue_date", None)
        if first is None or start is None:
            return False
        return inputs.settlement_date < first and (first - start).days > normal_coupon_period_days(inputs) * 1.10
    except Exception:
        return False


def is_ligne_posterieure(inputs: BondInputs) -> bool:
    manual = str(getattr(inputs, "nature_ligne", "Ligne normale")).lower().startswith("ligne post")
    return bool(manual or is_ligne_posterieure_auto(inputs))


def forward_rate_from_curve(t1: float, t2: float, curve: pd.DataFrame, method: str, round_interpolated_rate: bool = True) -> float:
    """
    Taux forward actuariel entre t1 et t2 extrait de la courbe BAM.
    Utilisé pour projeter les coupons FRN lorsque l'utilisateur choisit le mode forward.
    """
    t1 = max(float(t1), 0.0)
    t2 = max(float(t2), t1 + 1e-8)
    z1 = interpolate_zero_rate(max(t1, 1/365), curve, method, target_days=max(t1 * 365.0, 1.0), round_result=round_interpolated_rate)
    z2 = interpolate_zero_rate(max(t2, 1/365), curve, method, target_days=max(t2 * 365.0, 1.0), round_result=round_interpolated_rate)
    return ((1.0 + z2) ** t2 / ((1.0 + z1) ** t1)) ** (1.0 / (t2 - t1)) - 1.0


def ammc_interpolated_rate(inputs: BondInputs, curve: pd.DataFrame, residual_days: int, shift_bps: float = 0.0) -> float:
    """
    Article 6 : taux unique interpolé à la maturité résiduelle du titre.
    Les spreads saisis sont ajoutés pour les titres non souverains.
    """
    A = ammc_year_base(inputs.settlement_date)
    t = max(residual_days / A, 1 / A)
    tr = interpolate_zero_rate(t, curve, inputs.interpolation_method, target_days=residual_days, round_result=inputs.round_interpolated_rate)
    return taux_courbe_arrondi_plus_spread(
        tr,
        spread_total_bps(inputs) / 10000.0,
        shift_bps / 10000.0,
        inputs.round_interpolated_rate,
    )


def ammc_price(inputs: BondInputs, curve: pd.DataFrame, cf: Optional[pd.DataFrame] = None, shift_bps: float = 0.0) -> Dict[str, Any]:
    """
    Prix réglementaire AMMC/CDVM pour les cas standards de la circulaire 02/04.

    V12.2 :
    - le seuil 'un an' est calendaire, pas simplement <= 366 jours ;
    - le prix net fiscal suit la même formule AMMC que le brut, avec fiscalité sur les coupons/intérêts.
    """
    out = {
        "applicable": False,
        "dirty": np.nan,
        "dirty_net": np.nan,
        "tr_ammc": np.nan,
        "formule": "",
        "ecart_dcf": np.nan,
        "base_annee": np.nan,
        "Mi_jours": np.nan,
        "Mr_jours": np.nan,
        "nj_jours": np.nan,
        "nature_ligne": getattr(inputs, "nature_ligne", "Ligne normale"),
        "conformite_ammc": "Hors périmètre formule standard",
        "message_conformite": "",
        "premier_pilier_jours": np.nan,
        "article_6_3_controle": "",
        "article_6_3_message": "",
    }

    if inputs.maturity_date <= inputs.settlement_date or inputs.nominal <= 0:
        out["message_conformite"] = "Titre échu ou nominal invalide."
        return out

    residual_days = max((inputs.maturity_date - inputs.settlement_date).days, 0)
    initial_days = max((inputs.maturity_date - inputs.issue_date).days, 0)
    is_initial_le_1y = initial_days <= 366
    is_residual_le_1y = residual_days <= 365
    curve_ctrl = article_6_3_curve_control(curve, residual_days)

    A = ammc_year_base(inputs.settlement_date)
    tr = ammc_interpolated_rate(inputs, curve, residual_days, shift_bps=shift_bps)
    N = inputs.nominal
    tf = inputs.coupon_rate
    tax = max(0.0, min(float(inputs.tax_rate), 1.0))
    is_post_auto = is_ligne_posterieure_auto(inputs)
    is_post = is_ligne_posterieure(inputs)

    out.update({
        "Mi_jours": initial_days,
        "Mr_jours": residual_days,
        "base_annee": A,
        "tr_ammc": tr,
        "ligne_posterieure_auto_detectee": bool(is_post_auto),
        "premier_pilier_jours": curve_ctrl.get("premier_pilier_jours", np.nan),
        "article_6_3_controle": curve_ctrl.get("article_6_3_controle", ""),
        "article_6_3_message": curve_ctrl.get("article_6_3_message", ""),
    })

    # La section II et l'annexe visent les titres à coupons annuels, à taux fixe, in fine.
    if is_fixed_infine_type(inputs) and inputs.frequency != 1:
        out["conformite_ammc"] = "Hors AMMC strict — coupon non annuel"
        out["message_conformite"] = (
            "La circulaire 02/04 vise les titres à coupons annuels. "
            "Ce titre est valorisé par méthode financière généralisée, pas par formule AMMC stricte."
        )
        return out

    # Formule (1) : BDT / court terme.
    if inputs.type == "BDT / zéro coupon court terme" and is_initial_le_1y:
        interest = N * tf * initial_days / 360.0
        redemption = N + interest
        redemption_net = N + interest * (1.0 - tax)
        denom = 1.0 + tr * residual_days / 360.0
        dirty = redemption / denom
        dirty_net = redemption_net / denom
        out.update({
            "applicable": True,
            "dirty": dirty,
            "dirty_net": dirty_net,
            "formule": "AMMC (1) BDT court terme : N*(1+tf*Mi/360)/(1+tr*Mr/360)",
            "base_annee": 360,
            "conformite_ammc": "Conforme AMMC",
            "message_conformite": "BDT court terme : seuil calendaire 1 an incluant les années bissextiles jusqu’à 366 jours ; prix net fiscal aligné sur la formule AMMC.",
        })
        return out

    # Formule (4.2) prioritaire : ligne postérieure avec un seul flux restant.
    # On la traite explicitement avant la branche résiduelle <= 1 an afin d'activer
    # la convention dédiée lorsque la structure de flux ne contient qu'un flux.
    if is_fixed_infine_type(inputs) and is_post and cf is not None and not cf.empty:
        cf_one = cf.copy()
        cf_one["date_flux_tmp"] = pd.to_datetime(cf_one["date_flux"], errors="coerce")
        cf_one = cf_one.sort_values("date_flux_tmp")
        if len(cf_one) == 1:
            next_coupon_date = cf_one["date_flux_tmp"].iloc[0].date()
            nj = max((next_coupon_date - inputs.settlement_date).days, 0)
            first_offset = nj / A
            out["nj_jours"] = nj
            interest = N * tf * initial_days / A
            numerator = N + interest
            numerator_net = N + interest * (1.0 - tax)
            denom = (1.0 + tr) ** first_offset
            dirty = numerator / denom
            dirty_net = numerator_net / denom
            out.update({
                "applicable": True,
                "dirty": dirty,
                "dirty_net": dirty_net,
                "formule": "AMMC (4.2) ligne postérieure 1 flux : N*(1+tf*Mi/A)/(1+tr)^(nj/A)",
                "conformite_ammc": "Conforme AMMC",
                "message_conformite": ("Ligne postérieure avec un seul flux restant. Prix net fiscal aligné." + (" Détection automatique activée." if is_post_auto else "")),
            })
            return out

    # Formules (2) et (3) : in fine avec maturité résiduelle <= 365 jours.
    if is_fixed_infine_type(inputs) and is_residual_le_1y:
        if is_post or is_initial_le_1y:
            interest = N * tf * initial_days / A
            numerator = N + interest
            numerator_net = N + interest * (1.0 - tax)
            formula = "AMMC (3) ligne postérieure <=365 jours : N*(1+tf*Mi/A)/(1+tr*Mr/360)"
            msg = "Ligne postérieure ou maturité initiale courte : coupon calculé sur Mi/A."
        else:
            interest = N * tf
            numerator = N + interest
            numerator_net = N + interest * (1.0 - tax)
            formula = "AMMC (2) in fine Mr<=365 jours : N*(1+tf)/(1+tr*Mr/360)"
            msg = "Ligne normale : coupon annuel complet retenu."

        denom = 1.0 + tr * residual_days / 360.0
        dirty = numerator / denom
        dirty_net = numerator_net / denom
        out.update({
            "applicable": True,
            "dirty": dirty,
            "dirty_net": dirty_net,
            "formule": formula,
            "base_annee": A,
            "conformite_ammc": "Conforme AMMC",
            "message_conformite": msg + " Prix net fiscal aligné sur la même formule.",
        })
        return out

    # Formules (4) : in fine > 1 an.
    if is_fixed_infine_type(inputs) and (not is_residual_le_1y) and cf is not None and not cf.empty:
        cf_future = cf.copy()
        cf_future["date_flux_tmp"] = pd.to_datetime(cf_future["date_flux"], errors="coerce")
        cf_future = cf_future.sort_values("date_flux_tmp")
        n = len(cf_future)

        next_coupon_date = cf_future["date_flux_tmp"].iloc[0].date()
        nj = max((next_coupon_date - inputs.settlement_date).days, 0)
        first_offset = nj / A
        out["nj_jours"] = nj

        # Formule (4.2) : ligne postérieure / 1 flux restant.
        if is_post and n == 1:
            interest = N * tf * initial_days / A
            numerator = N + interest
            numerator_net = N + interest * (1.0 - tax)
            denom = (1.0 + tr) ** first_offset
            dirty = numerator / denom
            dirty_net = numerator_net / denom
            out.update({
                "applicable": True,
                "dirty": dirty,
                "dirty_net": dirty_net,
                "formule": "AMMC (4.2) ligne postérieure 1 flux : N*(1+tf*Mi/A)/(1+tr)^(nj/A)",
                "conformite_ammc": "Conforme AMMC",
                "message_conformite": ("Ligne postérieure avec un seul flux restant. Prix net fiscal aligné." + (" Détection automatique activée." if is_post_auto else "")),
            })
            return out

        # Formule (4.3) : ligne postérieure avant premier coupon / plusieurs flux.
        if is_post and inputs.settlement_date < next_coupon_date and n > 1:
            dirty = 0.0
            dirty_net = 0.0
            freq = max(inputs.frequency, 1)
            coupon_periodique = N * tf / freq
            coupon_periodique_net = coupon_periodique * (1.0 - tax)

            d1c_dem = max((next_coupon_date - inputs.issue_date).days, 0)
            coupon_long = N * tf * d1c_dem / A
            coupon_long_net = coupon_long * (1.0 - tax)

            # Premier coupon long : N * tf * (D1c - DEm) / A, actualisé à nj/A.
            dirty += coupon_long / ((1.0 + tr) ** first_offset)
            dirty_net += coupon_long_net / ((1.0 + tr) ** first_offset)

            # Coupons périodiques suivants.
            for k in range(2, n + 1):
                exponent = first_offset + (k - 1) / freq
                dirty += coupon_periodique / ((1.0 + tr) ** exponent)
                dirty_net += coupon_periodique_net / ((1.0 + tr) ** exponent)

            # Principal à l'échéance.
            principal_exp = first_offset + (n - 1) / freq
            dirty += N / ((1.0 + tr) ** principal_exp)
            dirty_net += N / ((1.0 + tr) ** principal_exp)

            out.update({
                "applicable": True,
                "dirty": dirty,
                "dirty_net": dirty_net,
                "formule": "AMMC (4.3) ligne postérieure avant 1er coupon : 1er coupon long N*tf*(D1c-DEm)/A puis coupons normaux",
                "conformite_ammc": "Conforme AMMC avec hypothèse ligne postérieure",
                "message_conformite": ("Premier coupon long détecté/appliqué. Prix net fiscal aligné." + (" Détection automatique activée." if is_post_auto else "")),
                "first_coupon_long_detected": bool(is_post_auto),
                "first_coupon_long_days": d1c_dem,
                "first_coupon_long_amount": coupon_long,
            })
            return out

        # Formule (4.1) : ligne normale.
        dirty = 0.0
        dirty_net = 0.0
        freq = max(inputs.frequency, 1)
        coupon_periodique = N * tf / freq
        coupon_periodique_net = coupon_periodique * (1.0 - tax)
        for k in range(1, n + 1):
            exponent = first_offset + (k - 1) / freq
            dirty += coupon_periodique / ((1.0 + tr) ** exponent)
            dirty_net += coupon_periodique_net / ((1.0 + tr) ** exponent)

        principal_pv = N / ((1.0 + tr) ** (first_offset + (n - 1) / freq))
        dirty += principal_pv
        dirty_net += principal_pv

        out.update({
            "applicable": True,
            "dirty": dirty,
            "dirty_net": dirty_net,
            "formule": "AMMC (4.1) in fine Mr>1 an : coupon constant, taux unique, premier décalage nj/A puis périodes annuelles",
            "conformite_ammc": "Conforme AMMC",
            "message_conformite": "Ligne normale in fine avec coupon unitaire constant. Prix net fiscal aligné sur la formule AMMC.",
        })
        return out

    # Hors périmètre formule standard.
    if "FPCT" in str(inputs.type).upper():
        out["conformite_ammc"] = "Hors formules AMMC — FPCT"
        out["message_conformite"] = "FPCT : utiliser la dernière évaluation connue prévue par le règlement de gestion."
    elif inputs.type == "Obligation à taux révisable / variable":
        out["conformite_ammc"] = "Méthode financière reconnue — hors formules AMMC standard"
        out["message_conformite"] = "Taux variable : méthode financière à documenter/valider, hors annexe (1) à (4.3)."
    elif inputs.type == "Obligation amortissable":
        out["conformite_ammc"] = "Méthode financière reconnue — échéancier contractuel requis"
        out["message_conformite"] = "Amortissable : hors formules AMMC in fine. Échéancier contractuel ou CRD fiable requis."
    elif inputs.type == "Obligation perpétuelle":
        out["conformite_ammc"] = "Méthode financière reconnue — hors formules AMMC standard"
        out["message_conformite"] = "Perpétuelle : formule financière spécifique hors cas standards de la circulaire."
    return out



AMORTISSABLE_CURVE_TYPES = ["BAM interpolé", "Zéro-coupon direct", "Bootstrap ZC"]


def normalize_amortissable_curve_type(value: Any) -> str:
    """Normalise le choix de courbe pour les obligations amortissables.

    - BAM interpolé : interpolation directe des taux BAM bruts, sans ZC/bootstrap.
    - Zéro-coupon direct : utilise une colonne ZC fournie dans la courbe uploadée si elle existe.
    - Bootstrap ZC : reconstitue la courbe zéro-coupon depuis les taux BAM avec forward/backward.
    """
    raw = str(value or "").strip().lower()
    raw = raw.replace("é", "e").replace("è", "e").replace("ê", "e").replace("à", "a")
    raw = raw.replace("_", " ").replace("-", " ")
    raw = " ".join(raw.split())
    if raw in {"bam", "bam interpole", "bam brut", "bam direct", "interpolation bam", "taux bam interpole"}:
        return "BAM interpolé"
    if raw in {"zero", "zc", "zero coupon", "zero coupon direct", "zc direct", "courbe zc", "courbe zero coupon", "zero coupon interpole"}:
        return "Zéro-coupon direct"
    if raw in {"bootstrap", "bootstrap zc", "zc bootstrap", "zero coupon bootstrap", "zc reconstitue", "zero coupon reconstitue", "courbe ammc", "ammc"}:
        return "Bootstrap ZC"
    # Valeur par défaut : comportement historique de l'app V32.5.
    return "Bootstrap ZC"


def _direct_zero_coupon_curve(curve: pd.DataFrame) -> tuple[Optional[pd.DataFrame], str]:
    """Retourne une courbe ZC directe si l'upload contient une colonne exploitable.

    Le moteur ne bootstrappe pas dans ce mode : s'il n'y a pas de colonne ZC explicite,
    l'appelant doit décider du fallback et tracer la source utilisée.
    """
    if curve is None or curve.empty:
        return None, ""
    candidates = [
        "taux_zc_reconstitue", "taux_zero_coupon", "taux_zero_coupon_pct",
        "taux_zc", "zero_coupon", "zc", "spot_rate", "taux_spot",
    ]
    lower_map = {str(c).strip().lower(): c for c in curve.columns}
    for cand in candidates:
        if cand in lower_map:
            col = lower_map[cand]
            tmp = curve.copy()
            vals = pd.to_numeric(tmp[col], errors="coerce")
            # Si la colonne semble exprimée en %, la convertir en décimal.
            if vals.dropna().abs().median() > 1.0:
                vals = vals / 100.0
            tmp["taux_moyen_pondere"] = vals
            return tmp, str(col)
    return None, ""


def amortissable_curve_rate_for_flux(
    inputs: BondInputs,
    curve: pd.DataFrame,
    zc_curve_for_pricing: pd.DataFrame,
    t: float,
    target_days: int,
    taux_bam_brut: float,
) -> tuple[float, float, str, str]:
    """Choisit le taux par flux d'une amortissable selon l'option utilisateur V33.

    Retourne : (taux_base_utilise, taux_zc_reconstitue_export, source_taux, mode_normalise)
    """
    mode = normalize_amortissable_curve_type(getattr(inputs, "amortissable_curve_type", "Bootstrap ZC"))
    if mode == "BAM interpolé":
        return float(taux_bam_brut), np.nan, "BAM brut interpolé", mode

    if mode == "Zéro-coupon direct":
        direct_curve, direct_col = _direct_zero_coupon_curve(curve)
        if direct_curve is not None:
            z = interpolate_zero_rate(
                t,
                direct_curve,
                inputs.interpolation_method,
                target_days=target_days,
                round_result=inputs.round_interpolated_rate,
            )
            return float(z), float(z), f"Zéro-coupon direct ({direct_col})", mode
        # Pas de colonne ZC : fallback volontaire et visible vers BAM brut, sans bootstrap caché.
        return float(taux_bam_brut), np.nan, "Zéro-coupon direct absent — fallback BAM brut", mode

    z = interpolate_zero_coupon_rate(
        t,
        zc_curve_for_pricing,
        inputs.interpolation_method,
        target_days=target_days,
        round_result=inputs.round_interpolated_rate,
        bootstrap_method=inputs.bootstrap_method_zc,
    )
    return float(z), float(z), "ZC reconstitué AMMC", "Bootstrap ZC"

def load_custom_schedule(schedule_df: pd.DataFrame, inputs: BondInputs, curve: pd.DataFrame) -> pd.DataFrame:
    """Échéancier uploadé : date_flux, coupon, principal. Les montants sont par titre."""
    if schedule_df is None or schedule_df.empty:
        return pd.DataFrame()

    raw = schedule_df.copy()
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    date_col = "date_flux" if "date_flux" in raw.columns else raw.columns[0]
    coupon_col = "coupon" if "coupon" in raw.columns else ("coupon_brut" if "coupon_brut" in raw.columns else None)
    principal_col = "principal" if "principal" in raw.columns else None
    capital_col = "capital_debut" if "capital_debut" in raw.columns else None

    rows = []
    zc_curve_for_pricing = curve
    if (
        inputs.type == "Obligation amortissable"
        and normalize_amortissable_curve_type(getattr(inputs, "amortissable_curve_type", "Bootstrap ZC")) == "Bootstrap ZC"
        and curve is not None and not curve.empty
    ):
        try:
            zc_curve_for_pricing = bootstrap_zero_coupon_curve(curve, coupon_schedule_method=inputs.bootstrap_method_zc)
        except Exception:
            zc_curve_for_pricing = curve
    for i, r in raw.iterrows():
        pay_date = as_date(r.get(date_col))
        if pay_date <= inputs.settlement_date:
            continue
        t = discount_year_fraction(inputs, inputs.settlement_date, pay_date)
        coupon = float(r.get(coupon_col, 0.0) or 0.0) if coupon_col else 0.0
        principal = float(r.get(principal_col, 0.0) or 0.0) if principal_col else 0.0
        target_days_cf = max((pay_date - inputs.settlement_date).days, 1)
        s = spread_total_bps(inputs) / 10000.0
        taux_bam_brut = interpolate_zero_rate(t, curve, inputs.interpolation_method, target_days=target_days_cf, round_result=inputs.round_interpolated_rate)
        if inputs.pricing_mode == "Taux unique interpolé à maturité":
            days_mat = max((inputs.maturity_date - inputs.settlement_date).days, 1)
            t_mat = discount_year_fraction(inputs, inputs.settlement_date, inputs.maturity_date)
            z = interpolate_zero_rate(t_mat, curve, inputs.interpolation_method, target_days=days_mat, round_result=inputs.round_interpolated_rate)
            zc_export = np.nan
            taux_source = "Taux unique interpolé à maturité"
            curve_type_effectif = ""
        elif inputs.type == "Obligation amortissable":
            z, zc_export, taux_source, curve_type_effectif = amortissable_curve_rate_for_flux(
                inputs, curve, zc_curve_for_pricing, t, target_days_cf, taux_bam_brut
            )
        else:
            z = taux_bam_brut
            zc_export = np.nan
            taux_source = "BAM brut interpolé"
            curve_type_effectif = ""
        taux_actu = taux_courbe_arrondi_plus_spread(z, s, 0.0, inputs.round_interpolated_rate)
        df = discount_factor(taux_actu, t, inputs.compounding)
        cf = coupon + principal
        rows.append({
            "id": inputs.id, "emetteur": inputs.emetteur, "type": inputs.type,
            "periode": i + 1, "date_flux": pay_date, "capital_debut": (float(r.get(capital_col, np.nan)) if capital_col else np.nan),
            "jours_coupon": np.nan, "yf_coupon": np.nan, "annees_flux": t,
            "taux_ref_utilise": np.nan, "taux_coupon_utilise": np.nan,
            "coupon_brut": coupon, "coupon_net": coupon * (1.0 - inputs.tax_rate),
            "principal": principal, "cashflow_brut": cf,
            "cashflow_net": coupon * (1.0 - inputs.tax_rate) + principal,
            "taux_zero_interpole": z, "taux_zc_reconstitue": (zc_export if inputs.type == "Obligation amortissable" else np.nan),
            "taux_bam_brut_interpole": taux_bam_brut, "taux_source": taux_source,
            "type_courbe_amortissable": (curve_type_effectif if inputs.type == "Obligation amortissable" else ""),
            "methode_bootstrap_zc": inputs.bootstrap_method_zc,
            "spread_total": s, "taux_actualisation": taux_actu, "arrondi_taux_interpole": inputs.round_interpolated_rate,
            "df": df, "pv_brut": cf * df,
            "pv_net": (coupon * (1.0 - inputs.tax_rate) + principal) * df,
            "capital_fin": np.nan, "source_cashflow": "echeancier_personnalise"
        })
    return pd.DataFrame(rows)


def variable_coupon_from_table(var_df: pd.DataFrame, pay_date: date, default_rate: float) -> float:
    """Table : date_flux,taux_reference_pct,coupon_total_pct optionnel."""
    if var_df is None or var_df.empty:
        return default_rate
    raw = var_df.copy()
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    if "date_flux" not in raw.columns:
        return default_rate
    raw["date_flux_dt"] = pd.to_datetime(raw["date_flux"], dayfirst=True, errors="coerce").dt.date
    m = raw[raw["date_flux_dt"] == pay_date]
    if m.empty:
        return default_rate
    r = m.iloc[0]
    if "coupon_total_pct" in raw.columns and not pd.isna(r.get("coupon_total_pct")):
        return float(r.get("coupon_total_pct")) / 100.0
    if "taux_reference_pct" in raw.columns and not pd.isna(r.get("taux_reference_pct")):
        return float(r.get("taux_reference_pct")) / 100.0 + default_rate
    return default_rate




def get_variable_coupon_rate(
    inputs: BondInputs,
    idx: int,
    pay_date: date,
    curve: pd.DataFrame,
    variable_rates_table: Optional[pd.DataFrame] = None,
) -> Tuple[float, float, str]:
    """
    Retourne (coupon_rate_total, reference_rate_used, source).

    V8 - logique FRN marocaine :
    - Le coupon = taux de référence BAM contractuel + marge.
    - Le coupon courant déjà fixé s'applique au premier flux futur.
    - Pour les coupons non encore fixés, plusieurs modes sont possibles.
    - Le mode "FRN par au prochain reset" ne valorise que jusqu'au prochain reset,
      en supposant que le titre revient près du pair au reset si la marge contractuelle
      est cohérente avec le risque de marché.
    """
    margin = inputs.margin_bps / 10000.0

    if variable_rates_table is not None and not variable_rates_table.empty:
        rate = variable_coupon_from_table(variable_rates_table, pay_date, margin)
        return rate, rate - margin, "table_taux_variables"

    mode = inputs.variable_projection_mode or "Coupon courant fixé puis projection courbe"

    # Premier flux : coupon courant déjà fixé, s'il est fourni.
    if inputs.current_coupon_rate is not None and inputs.current_coupon_rate > 0:
        if idx == 1 and mode in [
            "Coupon courant fixé puis projection courbe",
            "FRN par au prochain reset recommandé",
            "FRN complet projeté courbe + marge",
        ]:
            return inputs.current_coupon_rate, max(0.0, inputs.current_coupon_rate - margin), "coupon_courant_premiere_periode"

        if mode == "Coupon courant constant jusqu'échéance":
            return inputs.current_coupon_rate, max(0.0, inputs.current_coupon_rate - margin), "coupon_courant_constant"

    if mode == "Taux Maroclear/coupon facial constant":
        return inputs.coupon_rate, max(0.0, inputs.coupon_rate - margin), "coupon_maroclear_constant"

    if mode == "Taux référence manuel constant + marge" or inputs.variable_ref_mode == "Taux de référence manuel constant":
        ref = inputs.manual_ref_rate
        return ref + margin, ref, "reference_manuelle_constante"

    if mode == "Projection forwards + marge":
        # Projection plus rigoureuse : taux forward entre la période précédente et la date de flux.
        # V31 : la détection d'un stub court se fait en jours calendaires, pas via
        # t2 < 1/freq. Une période semestrielle régulière de 181 jours vaut 0.4959
        # en ACT/365 et ne doit pas être classée comme stub.
        t2 = max(discount_year_fraction(inputs, inputs.settlement_date, pay_date), 1/365)
        freq_reset = max(inputs.reset_frequency or inputs.frequency, 1)
        period = 1.0 / freq_reset
        days_to_coupon = max((pay_date - inputs.settlement_date).days, 1)
        period_days = max(int(round(365.0 / freq_reset)), 1)
        if days_to_coupon < period_days * 0.85:
            ref = interpolate_zero_rate(t2, curve, inputs.interpolation_method, target_days=days_to_coupon, round_result=inputs.round_interpolated_rate)
            return ref + margin, ref, "spot_bam_stub_plus_marge"
        t1 = max(t2 - period, 0.0)
        ref = forward_rate_from_curve(t1, t2, curve, inputs.interpolation_method, inputs.round_interpolated_rate)
        return ref + margin, ref, "forward_bam_plus_marge"

    if mode == "Courbe BAM + marge":
        ref_t = max(inputs.ref_tenor_days / 365.0, 1 / 365.0)
        ref = interpolate_zero_rate(ref_t, curve, inputs.interpolation_method, target_days=inputs.ref_tenor_days, round_result=inputs.round_interpolated_rate)
        return ref + margin, ref, "courbe_bam_plus_marge"

    # Mode courbe BAM par défaut : on projette la référence contractuelle depuis le tenor choisi.
    ref_t = max(inputs.ref_tenor_days / 365.0, 1 / 365.0)
    ref = interpolate_zero_rate(ref_t, curve, inputs.interpolation_method, target_days=inputs.ref_tenor_days, round_result=inputs.round_interpolated_rate)
    return ref + margin, ref, "courbe_bam_plus_marge"


def build_frn_reset_proxy_cashflow(
    inputs: BondInputs,
    curve: pd.DataFrame,
    full_schedule: List[date],
    variable_rates_table: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Valorisation FRN "reset au pair" sans échéancier Excel.

    Principe financier :
    - Une obligation à taux variable se réajuste à chaque date de reset.
    - Juste après le reset, si la marge contractuelle correspond au risque exigé,
      la valeur clean est proche du pair.
    - Entre deux resets, on valorise surtout le coupon déjà fixé jusqu'au prochain reset
      et le retour au pair au prochain reset.

    Modèle :
    P_dirty ≈ (Nominal + Coupon courant de la période) / (1 + taux_discount_court)^t
    Puis P_clean = P_dirty - intérêts courus.

    Le flux "principal" ici est un proxy de valeur de revente au pair au reset,
    pas un vrai remboursement juridique du principal.
    """
    schedule = [d for d in full_schedule if d > inputs.settlement_date]
    if not schedule:
        return pd.DataFrame()

    pay_date = schedule[0]
    prev_date = get_previous_coupon_date(full_schedule, pay_date, inputs.accrual_start_date or inputs.issue_date)

    yf_coupon_full = year_fraction(prev_date, pay_date, inputs.day_count_coupon, inputs.frequency, prev_date, pay_date)
    t = discount_year_fraction(inputs, inputs.settlement_date, pay_date)

    coupon_rate_used, ref_rate_used, rate_source = get_variable_coupon_rate(
        inputs, 1, pay_date, curve, variable_rates_table
    )
    coupon = inputs.nominal * coupon_rate_used * yf_coupon_full

    # Discount court jusqu'au prochain reset/coupon.
    # On utilise la référence courbe sur la maturité t + spread total.
    target_days_cf = max((pay_date - inputs.settlement_date).days, 1)
    z = interpolate_zero_rate(max(t, 1/365), curve, inputs.interpolation_method, target_days=target_days_cf, round_result=inputs.round_interpolated_rate)
    s = spread_total_bps(inputs) / 10000.0
    taux_actu = taux_courbe_arrondi_plus_spread(z, s, 0.0, inputs.round_interpolated_rate)
    df = discount_factor(taux_actu, t, inputs.compounding)

    cf = coupon + inputs.nominal
    return pd.DataFrame([{
        "id": inputs.id, "emetteur": inputs.emetteur, "type": inputs.type,
        "periode": 1, "date_flux": pay_date, "capital_debut": inputs.nominal,
        "jours_coupon": (pay_date - prev_date).days, "yf_coupon": yf_coupon_full,
        "annees_flux": t, "taux_ref_utilise": ref_rate_used,
        "taux_coupon_utilise": coupon_rate_used,
        "source_taux_variable": rate_source,
        "coupon_brut": coupon,
        "coupon_net": coupon * (1.0 - inputs.tax_rate),
        "principal": inputs.nominal,
        "cashflow_brut": cf,
        "cashflow_net": coupon * (1.0 - inputs.tax_rate) + inputs.nominal,
        "taux_zero_interpole": z,
        "spread_total": s,
        "taux_actualisation": taux_actu, "arrondi_taux_interpole": inputs.round_interpolated_rate,
        "df": df,
        "pv_brut": cf * df,
        "pv_net": (coupon * (1.0 - inputs.tax_rate) + inputs.nominal) * df,
        "capital_fin": inputs.nominal,
        "source_cashflow": "frn_par_reset_proxy"
    }])

def build_cashflows(inputs: BondInputs, curve: pd.DataFrame, custom_schedule: Optional[pd.DataFrame] = None,
                    variable_rates_table: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    # V23.1 : un échéancier utilisateur confirmé doit toujours primer.
    # Ancien bug : les modes "Amortissement constant" / "In fine" pouvaient ignorer
    # l'échéancier uploadé tout en affichant une conformité utilisateur.
    if custom_schedule is not None and not custom_schedule.empty:
        return load_custom_schedule(custom_schedule, inputs, curve)

    n = inputs.nominal
    if n <= 0:
        return pd.DataFrame()

    freq = max(1, inputs.frequency)
    margin = inputs.margin_bps / 10000.0

    if inputs.type == "Obligation perpétuelle":
        months = int(12 / freq)
        full_schedule = [inputs.settlement_date + relativedelta(months=months * i) for i in range(1, 30 * freq + 1)]
    else:
        full_schedule = generate_coupon_schedule(inputs)

    future_schedule = [d for d in full_schedule if d > inputs.settlement_date]
    if not future_schedule and inputs.type != "Obligation perpétuelle":
        return pd.DataFrame()

    # V18.2 : mode système gérant.
    # On interpole un seul taux à la maturité du titre, puis on l'applique à tous les flux.
    maturity_unique_z = np.nan
    maturity_unique_rate = np.nan
    if inputs.pricing_mode == "Taux unique interpolé à maturité":
        t_mat = discount_year_fraction(inputs, inputs.settlement_date, inputs.maturity_date)
        days_mat = max((inputs.maturity_date - inputs.settlement_date).days, 1)
        maturity_unique_z = interpolate_zero_rate(
            t_mat,
            curve,
            inputs.interpolation_method,
            target_days=days_mat,
            round_result=inputs.round_interpolated_rate,
        )
        maturity_unique_rate = taux_courbe_arrondi_plus_spread(
            maturity_unique_z,
            spread_total_bps(inputs) / 10000.0,
            0.0,
            inputs.round_interpolated_rate,
        )

    if (
        inputs.type == "Obligation à taux révisable / variable"
        and inputs.variable_projection_mode == "FRN par au prochain reset recommandé"
    ):
        return build_frn_reset_proxy_cashflow(inputs, curve, full_schedule, variable_rates_table)

    rows = []
    curve_max_days = np.nan
    curve_mixed_dates = False
    if curve is not None and not curve.empty:
        if "days_to_maturity" in curve.columns:
            try:
                curve_max_days = float(pd.to_numeric(curve["days_to_maturity"], errors="coerce").max())
            except Exception:
                curve_max_days = np.nan
        if "date_valeur" in curve.columns:
            try:
                curve_mixed_dates = pd.to_datetime(curve["date_valeur"], errors="coerce").dropna().dt.date.nunique() > 1
            except Exception:
                curve_mixed_dates = False

    # V26 : bootstrap ZC une seule fois par titre, pas une fois par flux.
    zc_curve_for_pricing = curve
    if (
        inputs.type == "Obligation amortissable"
        and inputs.pricing_mode != "Taux unique interpolé à maturité"
        and normalize_amortissable_curve_type(getattr(inputs, "amortissable_curve_type", "Bootstrap ZC")) == "Bootstrap ZC"
        and curve is not None
        and not curve.empty
    ):
        try:
            zc_curve_for_pricing = bootstrap_zero_coupon_curve(curve, coupon_schedule_method=inputs.bootstrap_method_zc)
        except Exception:
            zc_curve_for_pricing = curve

    # V19 CLEAN : calendrier de principal séparé du calendrier coupon.
    coupon_dates_set = set(future_schedule)
    if inputs.type == "Obligation amortissable" and inputs.amortization_mode == "Annuités constantes":
        amort_state = amortization_annuity_state(inputs, full_schedule)
    elif inputs.type == "Obligation amortissable":
        amort_state = amortization_constant_state(inputs, full_schedule)
    else:
        amort_state = {"dates": [], "dates_set": set(), "total": 0, "past": 0, "future": 0, "amort": 0.0, "outstanding": n}

    # V29 : le calendrier de cash-flow doit être l'union des dates coupon et
    # des dates de remboursement principal. Sinon un titre avec coupon annuel
    # et amortissement semestriel perdait les flux de principal semestriels.
    # Les dates ajoutées hors calendrier coupon portent un principal uniquement.
    if inputs.type == "Obligation amortissable":
        principal_future_dates = [d for d in amort_state.get("dates", []) if d > inputs.settlement_date]
        future_schedule = sorted(set(future_schedule).union(principal_future_dates))

    total_periods = len(future_schedule)
    total_original_periods = max(1, int(amort_state.get("total", len(full_schedule) or 1)))
    past_periods = int(amort_state.get("past", 0))
    future_amort_periods = int(amort_state.get("future", 0))

    amort_const_original = float(amort_state.get("amort", n / max(1, len(full_schedule))))
    amort_const_future = amort_const_original
    deferred_auto_periods = 0
    deferred_auto_start_idx = 10**9

    annuity_payment_future = np.nan
    if inputs.type == "Obligation amortissable":
        if inputs.capital_restant_du_manuel and inputs.capital_restant_du_manuel > 0:
            # CRD confirmé : on amortit le capital courant sur les dates futures de principal.
            outstanding = max(0.0, float(inputs.capital_restant_du_manuel))
            amort_const_future = outstanding / max(future_amort_periods, 1)

        elif inputs.amortization_mode == "Différé automatique Maroclear":
            # Compatibilité anciens portefeuilles : le mode ne doit jamais neutraliser
            # le principal. On l'applique comme un amortissement constant sur les
            # dates de principal futures déterminées par la fréquence d'amortissement
            # et l'éventuelle période de grâce.
            outstanding = float(amort_state["outstanding"])
            amort_const_future = float(amort_state.get("amort", 0.0))
            future_dates = list(amort_state.get("dates", []))
            deferred_auto_periods = max(len(future_dates), 0)
            if future_dates:
                try:
                    deferred_auto_start_idx = future_schedule.index(future_dates[0]) + 1
                except ValueError:
                    deferred_auto_start_idx = 10**9
            else:
                deferred_auto_start_idx = 10**9

        elif inputs.amortization_mode == "Amortissement constant":
            # V20 : amortissement constant du capital courant sur les flux futurs
            # après période de grâce. Aucun amortissement passé n'est retranché.
            outstanding = float(amort_state["outstanding"])
            amort_const_future = amort_const_original
        elif inputs.amortization_mode == "Annuités constantes":
            # V26 : le CRD est reconstitué par récursion sur les annuités passées.
            # Sans CRD manuel, on ne repart plus du nominal initial en milieu de vie.
            outstanding = float(amort_state.get("outstanding", n))
            annuity_payment_future = float(amort_state.get("annuity_payment", np.nan))
            amort_const_future = np.nan
        else:
            outstanding = n
            amort_const_future = 0.0
    else:
        outstanding = n

    # V26 : si CRD manuel + annuités constantes, le premier bloc CRD manuel a
    # déjà fixé outstanding mais n'a pas encore calculé l'annuité future.
    if inputs.type == "Obligation amortissable" and inputs.amortization_mode == "Annuités constantes" and not np.isfinite(annuity_payment_future):
        pay_freq = max(1, int(getattr(inputs, "amortization_frequency", inputs.frequency) or inputs.frequency or 1))
        period_rate = float(inputs.coupon_rate) / float(pay_freq)
        periods_left = max(future_amort_periods or total_periods, 1)
        if abs(period_rate) < 1e-12:
            annuity_payment_future = outstanding / periods_left
        else:
            annuity_payment_future = outstanding * period_rate / (1.0 - (1.0 + period_rate) ** (-periods_left))

    for idx, pay_date in enumerate(future_schedule, start=1):
        is_coupon_date = (pay_date in coupon_dates_set) if inputs.type == "Obligation amortissable" else True
        prev_date = get_previous_coupon_date(full_schedule, pay_date, inputs.accrual_start_date or inputs.issue_date)
        yf_coupon = year_fraction(prev_date, pay_date, inputs.day_count_coupon, freq, prev_date, pay_date) if is_coupon_date else 0.0
        normal_yf = 1.0 / max(freq, 1)
        normal_days = 365.0 / max(freq, 1)
        coupon_long_flag = bool(is_coupon_date and (((pay_date - prev_date).days > normal_days * 1.10) or (yf_coupon > normal_yf * 1.10)))
        coupon_long_non_confirme = bool(coupon_long_flag and not inputs.allow_long_coupon_contractual)
        t = discount_year_fraction(inputs, inputs.settlement_date, pay_date)
        principal = 0.0
        ref_rate_used = np.nan
        coupon_rate_used = inputs.coupon_rate
        variable_rate_source = ""

        if inputs.type == "BDT / zéro coupon court terme":
            coupon = 0.0
            if idx == total_periods:
                initial_days = max((inputs.maturity_date - inputs.issue_date).days, 0)
                # AMMC formule (1) : le remboursement économique d'un BDT court terme
                # est N*(1+tf*Mi/360), et non le nominal facial seul.
                principal = outstanding * (1.0 + inputs.coupon_rate * initial_days / 360.0)

        elif inputs.type == "Obligation à taux révisable / variable":
            coupon_rate_used, ref_rate_used, variable_rate_source = get_variable_coupon_rate(
                inputs, idx, pay_date, curve, variable_rates_table
            )
            coupon = outstanding * coupon_rate_used * yf_coupon
            if idx == total_periods:
                principal = outstanding

        elif inputs.type == "Obligation amortissable":
            # V15.1 : coupon constant par période sur le CRD pour les amortissables fixes.
            # V26 : si un amortissable porte un coupon variable/révisable, on utilise
            # la même logique de coupon variable que les FRN au lieu de figer le facial.
            # V27 : ne pas déduire un coupon variable de la seule présence de margin_bps.
            # La marge peut représenter un spread de liquidité/crédit sur un amortissable fixe.
            # On bascule en variable uniquement si un champ de coupon variable explicite existe.
            # V27.2 : décision par titre, pas par présence de champs/table globale.
            # Une table de taux variable n'est utilisée que si le titre est explicitement
            # marqué variable. Cela évite de contaminer tous les amortissables fixes
            # quand une table existe dans l'application.
            is_amort_variable = bool(getattr(inputs, "variable_coupon_enabled", False))
            if not is_coupon_date:
                coupon = 0.0
            elif is_amort_variable:
                coupon_rate_used, ref_rate_used, variable_rate_source = get_variable_coupon_rate(
                    inputs, idx, pay_date, curve, variable_rates_table
                )
                coupon = outstanding * coupon_rate_used * yf_coupon
            else:
                coupon = outstanding * inputs.coupon_rate / max(freq, 1)

            if inputs.amortization_mode == "In fine":
                principal = outstanding if idx == total_periods else 0.0
            elif inputs.amortization_mode == "Annuités constantes":
                amort_dates_set = amort_state.get("dates_set", set()) if isinstance(amort_state, dict) else set()
                is_principal_date = (not amort_dates_set) or (pay_date in amort_dates_set)
                if idx == total_periods:
                    principal = outstanding
                elif is_principal_date:
                    principal = min(max(float(annuity_payment_future) - coupon, 0.0), outstanding)
                else:
                    principal = 0.0
            elif inputs.amortization_mode == "Différé automatique Maroclear":
                amort_dates_set = amort_state.get("dates_set", set()) if isinstance(amort_state, dict) else set()
                is_principal_date = (not amort_dates_set) or (pay_date in amort_dates_set)
                principal = min(amort_const_future, outstanding) if is_principal_date else 0.0
            elif inputs.amortization_mode == "Différé d’amortissement / CRD obligatoire" and not (inputs.capital_restant_du_manuel and inputs.capital_restant_du_manuel > 0):
                principal = 0.0
            else:
                # V19 : ne payer le principal que sur les dates de principal.
                # Si aucune date n'est disponible, fallback = toutes les dates futures.
                amort_dates_set = amort_state.get("dates_set", set()) if isinstance(amort_state, dict) else set()
                is_principal_date = (not amort_dates_set) or (pay_date in amort_dates_set)
                principal = min(amort_const_future, outstanding) if is_principal_date else 0.0

        else:
            if is_fixed_infine_type(inputs):
                # AMMC / marché marocain : coupon fixe constant par période,
                # sauf premier coupon long détecté depuis DEm jusqu'à D1c.
                if idx == 1 and is_ligne_posterieure_auto(inputs) and inputs.settlement_date < pay_date:
                    A_long = ammc_year_base(inputs.settlement_date)
                    d1c_dem = max((pay_date - inputs.issue_date).days, 0)
                    coupon = outstanding * inputs.coupon_rate * d1c_dem / A_long
                else:
                    coupon = outstanding * inputs.coupon_rate / max(freq, 1)
            else:
                coupon = outstanding * inputs.coupon_rate * yf_coupon

            if idx == total_periods:
                principal = outstanding

                # AMMC formules (2) et (3) pour le dernier flux d'une obligation in fine.
                # Si la maturité résiduelle est <= 1 an, la convention réglementaire utilise
                # le coupon annuel complet (Mi > 1 an) ou le coupon sur maturité initiale (Mi <= 1 an).
                residual_days = max((inputs.maturity_date - inputs.settlement_date).days, 0)
                initial_days = max((inputs.maturity_date - inputs.issue_date).days, 0)
                A = ammc_year_base(inputs.settlement_date)
                if is_fixed_infine_type(inputs) and residual_days <= 365:
                    if initial_days <= 365:
                        coupon = outstanding * inputs.coupon_rate * initial_days / A
                    else:
                        coupon = outstanding * inputs.coupon_rate

        if inputs.type == "Obligation perpétuelle":
            principal = 0.0

        gross_cf = coupon + principal
        net_cf = coupon * (1.0 - inputs.tax_rate) + principal
        # V27 : pour les BDT court terme, le remboursement brut contient déjà
        # l'intérêt économique N*tf*Mi/360 dans le principal grossifié. La fiscalité
        # doit porter sur cet intérêt, pas être ignorée parce que coupon == 0.
        if inputs.type == "BDT / zéro coupon court terme":
            initial_days_bdt = max((inputs.maturity_date - inputs.issue_date).days, 0)
            interest_bdt = outstanding * inputs.coupon_rate * initial_days_bdt / 360.0
            net_cf = outstanding + interest_bdt * (1.0 - inputs.tax_rate) if idx == total_periods else 0.0

        target_days_cf = max((pay_date - inputs.settlement_date).days, 1)
        s = spread_total_bps(inputs) / 10000.0
        taux_bam_brut = np.nan
        taux_source = ""
        if inputs.pricing_mode == "Taux unique interpolé à maturité":
            z = maturity_unique_z
            zc_export = np.nan
            taux_source = "Taux unique interpolé à maturité"
            curve_type_effectif = ""
            taux_actu = maturity_unique_rate
        else:
            taux_bam_brut = interpolate_zero_rate(t, curve, inputs.interpolation_method, target_days=target_days_cf, round_result=inputs.round_interpolated_rate)
            if inputs.type == "Obligation amortissable":
                # V33 : l'utilisateur choisit le type de courbe des amortissables :
                # BAM interpolé, ZC direct fourni, ou Bootstrap ZC.
                z, zc_export, taux_source, curve_type_effectif = amortissable_curve_rate_for_flux(
                    inputs, curve, zc_curve_for_pricing, t, target_days_cf, taux_bam_brut
                )
            else:
                z = taux_bam_brut
                zc_export = np.nan
                taux_source = "BAM brut interpolé"
                curve_type_effectif = ""
            taux_actu = taux_courbe_arrondi_plus_spread(z, s, 0.0, inputs.round_interpolated_rate)
        df = discount_factor(taux_actu, t, inputs.compounding)

        rows.append({
            "id": inputs.id, "emetteur": inputs.emetteur, "type": inputs.type,
            "periode": idx, "date_flux": pay_date, "capital_debut": outstanding,
            "crd_manuel_utilise": (inputs.capital_restant_du_manuel if inputs.type == "Obligation amortissable" and inputs.capital_restant_du_manuel > 0 else np.nan),
            "mode_amortissement": inputs.amortization_mode,
            "mode_amortissement_effectif": "Différé automatique Maroclear — amortissement constant daté" if inputs.amortization_mode == "Différé automatique Maroclear" else inputs.amortization_mode,
            "periode_grace_annees": (inputs.grace_period_years if inputs.type == "Obligation amortissable" else np.nan),
            "debut_grace": (inputs.grace_start_basis if inputs.type == "Obligation amortissable" else ""),
            "date_fin_grace": (amort_state.get("grace_end", np.nan) if inputs.type == "Obligation amortissable" else np.nan),
            "en_periode_grace": (pay_date <= amort_state.get("grace_end", date.min) if inputs.type == "Obligation amortissable" else np.nan),
            "amort_dates_total": (amort_state.get("total", np.nan) if inputs.type == "Obligation amortissable" else np.nan),
            "amort_dates_passees": (amort_state.get("past", np.nan) if inputs.type == "Obligation amortissable" else np.nan),
            "amort_dates_futures": (amort_state.get("future", np.nan) if inputs.type == "Obligation amortissable" else np.nan),
            "amortissement_unitaire": (amort_const_future if inputs.type == "Obligation amortissable" and inputs.amortization_mode in ["Amortissement constant", "Différé automatique Maroclear"] else (annuity_payment_future if inputs.type == "Obligation amortissable" and inputs.amortization_mode == "Annuités constantes" else np.nan)),
            "crd_mode": (amort_state.get("crd_mode", "") if inputs.type == "Obligation amortissable" else ""),
            "is_principal_date": (pay_date in amort_state.get("dates_set", set()) if inputs.type == "Obligation amortissable" else np.nan),
            "is_coupon_date": (is_coupon_date if inputs.type == "Obligation amortissable" else np.nan),
            "deferred_auto_start_idx": (deferred_auto_start_idx if inputs.type == "Obligation amortissable" and inputs.amortization_mode == "Différé automatique Maroclear" else np.nan),
            "deferred_auto_periods": (deferred_auto_periods if inputs.type == "Obligation amortissable" and inputs.amortization_mode == "Différé automatique Maroclear" else np.nan),
            "jours_coupon": (pay_date - prev_date).days, "yf_coupon": yf_coupon,
            "yf_coupon_normal": normal_yf, "jours_coupon_normal": normal_days, "coupon_long_flag": coupon_long_flag,
            "coupon_long_non_confirme": coupon_long_non_confirme,
            "annees_flux": t, "taux_ref_utilise": ref_rate_used,
            "source_taux_variable": variable_rate_source,
            "taux_coupon_utilise": coupon_rate_used, "coupon_brut": coupon,
            "coupon_net": coupon * (1.0 - inputs.tax_rate), "principal": principal,
            "cashflow_brut": gross_cf, "cashflow_net": net_cf,
            "taux_zero_interpole": z,
            "taux_zc_reconstitue": (zc_export if inputs.type == "Obligation amortissable" else np.nan),
            "taux_bam_brut_interpole": taux_bam_brut,
            "taux_source": taux_source,
            "type_courbe_amortissable": (curve_type_effectif if inputs.type == "Obligation amortissable" else ""),
            "spread_total": s,
            "taux_interpole_maturite": (maturity_unique_z if inputs.pricing_mode == "Taux unique interpolé à maturité" else np.nan),
            "taux_unique_applique": (maturity_unique_rate if inputs.pricing_mode == "Taux unique interpolé à maturité" else np.nan),
            "taux_actualisation": taux_actu, "arrondi_taux_interpole": inputs.round_interpolated_rate, "df": df,
            "jours_flux_actualisation": target_days_cf, "courbe_max_days": curve_max_days,
            "extrapolation_courbe": (bool(np.isfinite(curve_max_days) and target_days_cf > curve_max_days + 1e-9)),
            "courbe_dates_melangees": curve_mixed_dates,
            "pv_brut": gross_cf * df, "pv_net": net_cf * df,
            "capital_fin": max(0.0, outstanding - principal),
            "source_cashflow": "genere"
        })
        if inputs.type != "Obligation perpétuelle":
            outstanding = max(0.0, outstanding - principal)

    return pd.DataFrame(rows)


def amortization_outstanding_at_settlement(inputs: BondInputs, schedule: List[date]) -> float:
    """
    CRD pour IC amortissables.
    V26 : supporte aussi les annuités constantes et le différé automatique.
    """
    if inputs.type != "Obligation amortissable":
        return inputs.nominal
    if inputs.capital_restant_du_manuel and inputs.capital_restant_du_manuel > 0:
        return max(0.0, float(inputs.capital_restant_du_manuel))

    try:
        if inputs.amortization_mode == "Annuités constantes":
            return float(amortization_annuity_state(inputs, schedule)["outstanding"])
        if inputs.amortization_mode in ["Amortissement constant", "Différé automatique Maroclear"]:
            return float(amortization_constant_state(inputs, schedule)["outstanding"])
    except Exception:
        return inputs.nominal
    return inputs.nominal


def compute_accrued_interest_from_custom_schedule(
    inputs: BondInputs,
    cf: pd.DataFrame,
    curve: pd.DataFrame,
    variable_rates_table: Optional[pd.DataFrame] = None,
    custom_schedule: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Intérêts courus cohérents avec un échéancier personnalisé.

    V31 : ne dépend plus uniquement du DataFrame de cash-flows calculé, car
    build_cashflows() ne conserve que les flux futurs. Pour trouver le dernier
    coupon payé, on utilise d'abord l'échéancier utilisateur complet s'il est
    disponible, puis on reconstruit un calendrier théorique depuis l'émission.
    Cela évite de retomber à tort sur issue_date pour les titres déjà en vie.
    """
    if inputs.maturity_date <= inputs.settlement_date:
        return {"last_coupon": inputs.maturity_date, "next_coupon": inputs.maturity_date, "current_coupon_rate": 0.0,
                "yf_accrued": 0.0, "yf_period": 0.0, "full_coupon_period": 0.0,
                "accrued_interest": 0.0, "accrual_base": inputs.nominal,
                "accrual_source": "custom_schedule_matured"}

    # Source pour identifier les dates/coupons : on privilégie le fichier utilisateur complet.
    src_df = custom_schedule if custom_schedule is not None and not custom_schedule.empty else cf
    if src_df is None or src_df.empty:
        base_schedule = generate_coupon_schedule(inputs)
        last_coupon, next_coupon = find_coupon_period(base_schedule, inputs.settlement_date, inputs.accrual_start_date or inputs.issue_date)
        full_coupon = inputs.nominal * inputs.coupon_rate / max(inputs.frequency, 1)
        yf_accrued = year_fraction(last_coupon, inputs.settlement_date, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon)
        yf_period = max(year_fraction(last_coupon, next_coupon, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon), 1e-12)
        accrued = full_coupon * min(max(yf_accrued / yf_period, 0.0), 1.0)
        return {"last_coupon": last_coupon, "next_coupon": next_coupon, "current_coupon_rate": inputs.coupon_rate,
                "yf_accrued": yf_accrued, "yf_period": yf_period, "full_coupon_period": full_coupon,
                "accrued_interest": accrued, "accrual_base": inputs.nominal,
                "accrual_source": "custom_schedule_fallback_theoretical"}

    work = src_df.copy()
    work.columns = [str(c).strip().lower().replace(" ", "_") for c in work.columns]
    date_col = "date_flux" if "date_flux" in work.columns else work.columns[0]
    coupon_col = "coupon_brut" if "coupon_brut" in work.columns else ("coupon" if "coupon" in work.columns else None)
    capital_col = "capital_debut" if "capital_debut" in work.columns else None

    work["date_flux"] = pd.to_datetime(work[date_col], errors="coerce", dayfirst=True).dt.date
    work = work.dropna(subset=["date_flux"]).sort_values("date_flux")

    future = work[work["date_flux"] > inputs.settlement_date]
    if future.empty:
        return {"last_coupon": inputs.settlement_date, "next_coupon": inputs.settlement_date, "current_coupon_rate": 0.0,
                "yf_accrued": 0.0, "yf_period": 0.0, "full_coupon_period": 0.0,
                "accrued_interest": 0.0, "accrual_base": inputs.nominal,
                "accrual_source": "custom_schedule_no_future"}

    if coupon_col:
        coupons_future = future[pd.to_numeric(future[coupon_col], errors="coerce").fillna(0.0).abs() > 1e-12]
    else:
        coupons_future = future
    next_row = (coupons_future.iloc[0] if not coupons_future.empty else future.iloc[0])
    next_coupon = inputs.manual_next_coupon_date or next_row["date_flux"]

    # V31 : chercher le dernier coupon d'abord dans l'échéancier complet, puis dans le calendrier théorique.
    past_dates = sorted([d for d in work["date_flux"].dropna().tolist() if d <= inputs.settlement_date])
    theoretical_schedule = generate_coupon_schedule(inputs)
    theoretical_past = [d for d in theoretical_schedule if d <= inputs.settlement_date]
    last_coupon = inputs.manual_previous_coupon_date or (
        past_dates[-1] if past_dates else (
            theoretical_past[-1] if theoretical_past else (inputs.accrual_start_date or inputs.issue_date)
        )
    )
    if last_coupon >= next_coupon:
        # Fallback robuste : reculer d'une période normale depuis le prochain coupon.
        months = int(round(12 / max(inputs.frequency, 1)))
        candidate = next_coupon - relativedelta(months=months)
        if candidate < next_coupon and candidate <= inputs.settlement_date:
            last_coupon = candidate
        else:
            last_coupon = inputs.accrual_start_date or inputs.issue_date

    yf_accrued = year_fraction(last_coupon, inputs.settlement_date, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon)
    yf_period = max(year_fraction(last_coupon, next_coupon, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon), 1e-12)

    principal_col = "principal" if "principal" in work.columns else None
    capital_fin_col = "capital_fin" if "capital_fin" in work.columns else None

    def _num(v: Any, default: float = 0.0) -> float:
        try:
            x = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
            if pd.isna(x):
                return default
            return float(x)
        except Exception:
            return default

    def _infer_accrual_base() -> Tuple[float, str]:
        """CRD servant au coupon couru avec échéancier utilisateur.

        V32 : ne jamais déduire les intérêts courus d'un coupon futur réduit
        quand l'échéancier personnalisé ne contient que les flux restants.
        Pour un amortissable, la base correcte est le CRD au début de la
        période courante. On la cherche dans l'historique si disponible, puis
        dans capital_debut du prochain flux, puis dans la somme des principaux
        futurs (CRD restant), avant de retomber sur le CRD manuel/nominal.
        """
        # 1) Si le fichier utilisateur contient une ligne passée correspondant
        # au dernier coupon, le CRD courant est le capital APRES ce paiement.
        past_rows = work[work["date_flux"] <= inputs.settlement_date].copy()
        if not past_rows.empty:
            past_rows = past_rows.sort_values("date_flux")
            r = past_rows.iloc[-1]
            if capital_fin_col and capital_fin_col in r.index:
                val = _num(r.get(capital_fin_col), np.nan)
                if np.isfinite(val) and val > 0:
                    return val, "custom_schedule_capital_fin_passe"
            if capital_col and capital_col in r.index:
                val = _num(r.get(capital_col), np.nan)
                if np.isfinite(val) and val > 0:
                    principal_paid = _num(r.get(principal_col, 0.0), 0.0) if principal_col else 0.0
                    return max(0.0, val - max(principal_paid, 0.0)), "custom_schedule_capital_debut_moins_principal_passe"

        # 2) Fichier futur seulement : dans le format recommandé, capital_debut
        # du prochain flux est le CRD au début de la période d'accrual en cours.
        if capital_col and capital_col in next_row.index:
            val = _num(next_row.get(capital_col), np.nan)
            if np.isfinite(val) and val > 0:
                return val, "custom_schedule_capital_debut_prochain_flux"

        # 3) Si aucun capital_debut n'existe, la somme des principaux futurs
        # approxime le CRD restant pour un échéancier de remboursement complet.
        if principal_col and principal_col in future.columns:
            future_principal = pd.to_numeric(future[principal_col], errors="coerce").fillna(0.0)
            val = float(future_principal[future_principal > 0].sum())
            if val > 0:
                return val, "custom_schedule_somme_principaux_futurs"

        # 4) CRD manuel puis fallback nominal.
        try:
            if float(inputs.capital_restant_du_manuel or 0.0) > 0:
                return float(inputs.capital_restant_du_manuel), "crd_manuel"
        except Exception:
            pass
        return float(inputs.nominal), "nominal_fallback"

    accrual_base, accrual_base_source = _infer_accrual_base()

    if inputs.type == "Obligation amortissable" and inputs.amortization_mode != "In fine":
        # V32 : pour les amortissables, l'IC doit suivre le CRD courant, pas le
        # coupon_brut d'un flux futur possiblement réduit ou mal libellé.
        if getattr(inputs, "variable_coupon_enabled", False):
            current_rate, _, _ = get_variable_coupon_rate(inputs, 1, next_coupon, curve, variable_rates_table)
        else:
            current_rate = inputs.coupon_rate
        full_coupon = accrual_base * current_rate / max(inputs.frequency, 1)
        coupon_source = "crd_courant_x_taux"
    elif coupon_col:
        # In fine / cas non amortissables : le coupon custom explicite reste prioritaire.
        full_coupon = float(pd.to_numeric(pd.Series([next_row.get(coupon_col, 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        current_rate = (full_coupon * max(inputs.frequency, 1) / accrual_base) if accrual_base else inputs.coupon_rate
        coupon_source = "coupon_custom"
    else:
        current_rate = inputs.coupon_rate
        full_coupon = accrual_base * current_rate / max(inputs.frequency, 1)
        coupon_source = "crd_courant_x_taux_fallback"

    ratio = min(max(yf_accrued / yf_period, 0.0), 1.0)
    accrued = full_coupon * ratio
    return {"last_coupon": last_coupon, "next_coupon": next_coupon, "current_coupon_rate": current_rate,
            "yf_accrued": yf_accrued, "yf_period": yf_period, "full_coupon_period": full_coupon,
            "accrued_interest": accrued, "accrual_base": accrual_base,
            "accrual_base_source": accrual_base_source, "coupon_source": coupon_source,
            "accrual_source": "custom_schedule_v32"}


def compute_accrued_interest(
    inputs: BondInputs,
    schedule: List[date],
    curve: pd.DataFrame,
    variable_rates_table: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    # Titre déjà échu : il ne doit pas générer d'intérêt couru économique.
    if inputs.maturity_date <= inputs.settlement_date:
        return {"last_coupon": inputs.maturity_date, "next_coupon": inputs.maturity_date, "current_coupon_rate": 0.0,
                "yf_accrued": 0.0, "yf_period": 0.0,
                "full_coupon_period": 0.0, "accrued_interest": 0.0}

    accrual_start = inputs.accrual_start_date or inputs.issue_date

    if inputs.settlement_date <= accrual_start:
        nexts = [d for d in schedule if d > inputs.settlement_date]
        next_coupon0 = nexts[0] if nexts else inputs.maturity_date
        return {"last_coupon": accrual_start, "next_coupon": next_coupon0, "current_coupon_rate": 0.0,
                "yf_accrued": 0.0, "yf_period": year_fraction(accrual_start, next_coupon0, inputs.day_count_coupon, inputs.frequency, accrual_start, next_coupon0),
                "full_coupon_period": 0.0, "accrued_interest": 0.0}

    if inputs.type == "BDT / zéro coupon court terme":
        return {"last_coupon": accrual_start, "next_coupon": inputs.maturity_date, "current_coupon_rate": 0.0,
                "yf_accrued": 0.0, "yf_period": year_fraction(accrual_start, inputs.maturity_date, inputs.day_count_coupon, inputs.frequency, accrual_start, inputs.maturity_date),
                "full_coupon_period": 0.0, "accrued_interest": 0.0}

    last_coupon, next_coupon = find_coupon_period(schedule, inputs.settlement_date, accrual_start)

    if inputs.type == "Obligation à taux révisable / variable" or (inputs.type == "Obligation amortissable" and getattr(inputs, "variable_coupon_enabled", False)):
        current_rate, _, _ = get_variable_coupon_rate(inputs, 1, next_coupon, curve, variable_rates_table)
    else:
        current_rate = inputs.coupon_rate

    yf_accrued = year_fraction(last_coupon, inputs.settlement_date, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon)
    yf_period = max(year_fraction(last_coupon, next_coupon, inputs.day_count_coupon, inputs.frequency, last_coupon, next_coupon), 1e-12)

    accrual_base = amortization_outstanding_at_settlement(inputs, schedule)
    if inputs.type == "Obligation amortissable":
        # Cohérent avec build_cashflows : coupon constant par période sur CRD.
        full_coupon = accrual_base * current_rate / max(inputs.frequency, 1)
        accrued = full_coupon * min(max(yf_accrued / max(yf_period, 1e-12), 0.0), 1.0)
    else:
        accrued = accrual_base * current_rate * yf_accrued
        full_coupon = accrual_base * current_rate * yf_period
    return {"last_coupon": last_coupon, "next_coupon": next_coupon, "current_coupon_rate": current_rate,
            "yf_accrued": yf_accrued, "yf_period": yf_period, "full_coupon_period": full_coupon,
            "accrued_interest": accrued, "accrual_base": accrual_base}


def price_from_cf(cf: pd.DataFrame, shift_bps: float, compounding: str, net: bool = False,
                  short_shift_bps: float = 0.0, long_shift_bps: float = 0.0) -> float:
    if cf is None or cf.empty:
        return 0.0
    total = 0.0
    for _, r in cf.iterrows():
        t = float(r["annees_flux"])
        curve_shape_shift = short_shift_bps if t <= 2 else long_shift_bps if t >= 10 else short_shift_bps + (long_shift_bps - short_shift_bps) * ((t - 2) / 8)
        round_flag = bool(r.get("arrondi_taux_interpole", True)) if hasattr(r, "get") else True
        base_rate = float(r["taux_actualisation"]) if "taux_actualisation" in r and not pd.isna(r["taux_actualisation"]) else taux_courbe_arrondi_plus_spread(float(r["taux_zero_interpole"]), float(r["spread_total"]), 0.0, round_flag)
        rate = taux_courbe_arrondi_plus_spread(base_rate, 0.0, (shift_bps + curve_shape_shift) / 10000.0, round_flag)
        df = discount_factor(rate, t, compounding)
        cash = float(r["cashflow_net"] if net else r["cashflow_brut"])
        total += cash * df
    return total


def solve_ytm(cf: pd.DataFrame, price: float, compounding: str) -> float:
    if cf is None or cf.empty or price <= 0:
        return np.nan

    def f(y: float) -> float:
        if y <= -0.999999:
            return np.inf
        total = 0.0
        for _, r in cf.iterrows():
            total += float(r["cashflow_brut"]) * discount_factor(y, float(r["annees_flux"]), compounding)
        return total - price

    # Bracketing robuste : pas d'expansion infinie de la borne haute. On cherche
    # un changement de signe sur une grille large de rendements plausibles.
    grid = np.concatenate([
        np.linspace(-0.95, -0.01, 95),
        np.linspace(0.0, 0.50, 101),
        np.linspace(0.50, 5.00, 91),
    ])
    prev_y = float(grid[0])
    prev_f = f(prev_y)
    lo = hi = None
    flo = fhi = None
    for y in grid[1:]:
        fy = f(float(y))
        if not (np.isfinite(prev_f) and np.isfinite(fy)):
            prev_y, prev_f = float(y), fy
            continue
        if abs(fy) < 1e-10:
            return float(y)
        if prev_f * fy <= 0:
            lo, hi = prev_y, float(y)
            flo, fhi = prev_f, fy
            break
        prev_y, prev_f = float(y), fy
    if lo is None:
        return np.nan
    for _ in range(120):
        mid = (lo + hi) / 2.0
        fm = f(mid)
        if abs(fm) < 1e-10:
            return mid
        if flo * fm <= 0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return (lo + hi) / 2.0


def solve_zspread(cf: pd.DataFrame, market_dirty: float, compounding: str) -> float:
    if cf is None or cf.empty or market_dirty <= 0:
        return np.nan

    def f(s_bps: float) -> float:
        return price_from_cf(cf, s_bps, compounding, net=False) - market_dirty

    lo, hi = -2000.0, 5000.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return np.nan
    for _ in range(100):
        mid = (lo + hi) / 2
        fm = f(mid)
        if abs(fm) < 1e-7:
            return mid
        if flo * fm <= 0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return (lo + hi) / 2



def price_from_cf_pure_curve(cf: pd.DataFrame, shift_bps: float, compounding: str, net: bool = False) -> float:
    """Prix avec shift total au-dessus de la courbe pure, hors spread déjà saisi.

    Sert au Z-spread marché total vs courbe BAM/ZC. Contrairement à price_from_cf,
    cette fonction n'utilise pas `taux_actualisation` car celui-ci contient déjà
    le spread contractuel ou de crédit de l'instrument.
    """
    if cf is None or cf.empty:
        return 0.0
    total = 0.0
    for _, r in cf.iterrows():
        t = float(r["annees_flux"])
        base = np.nan
        for col in ["taux_zc_reconstitue", "taux_zero_interpole", "taux_bam_brut_interpole"]:
            if col in r and not pd.isna(r.get(col, np.nan)):
                base = float(r.get(col))
                break
        if pd.isna(base):
            base = float(r.get("taux_actualisation", 0.0)) - float(r.get("spread_total", 0.0))
        rate = float(base) + float(shift_bps) / 10000.0
        cash = float(r["cashflow_net"] if net else r["cashflow_brut"])
        total += cash * discount_factor(rate, t, compounding)
    return total


def solve_zspread_total(cf: pd.DataFrame, market_dirty: float, compounding: str) -> float:
    if cf is None or cf.empty or market_dirty <= 0:
        return np.nan

    def f(s_bps: float) -> float:
        return price_from_cf_pure_curve(cf, s_bps, compounding, net=False) - market_dirty

    lo, hi = -2000.0, 5000.0
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return np.nan
    for _ in range(100):
        mid = (lo + hi) / 2
        fm = f(mid)
        if abs(fm) < 1e-7:
            return mid
        if flo * fm <= 0:
            hi = mid
            fhi = fm
        else:
            lo = mid
            flo = fm
    return (lo + hi) / 2

def price_from_cf_flat_yield(cf: pd.DataFrame, ytm: float, compounding: str, net: bool = False) -> float:
    if cf is None or cf.empty or ytm <= -0.99:
        return 0.0
    total = 0.0
    for _, r in cf.iterrows():
        cash = float(r["cashflow_net"] if net else r["cashflow_brut"])
        total += cash * discount_factor(ytm, float(r["annees_flux"]), compounding)
    return total


def price_short_term_from_ytm(inputs: BondInputs, ytm: float, net: bool = False) -> float:
    residual_days = max((inputs.maturity_date - inputs.settlement_date).days, 0)
    initial_days = max((inputs.maturity_date - inputs.issue_date).days, 0)
    # AMMC : base 360 pour BDT court terme, base A=365/366 pour obligations privées/non-BDT.
    A = 360.0 if inputs.type == "BDT / zéro coupon court terme" else float(ammc_year_base(inputs.settlement_date))
    interest = inputs.nominal * inputs.coupon_rate * initial_days / A
    if net:
        interest *= (1.0 - inputs.tax_rate)
    redemption = inputs.nominal + interest
    return redemption / (1.0 + ytm * residual_days / A)


def option_adjusted_spread_approx(cf: pd.DataFrame, market_dirty: float, option_value: float, compounding: str, option_type: str) -> float:
    """
    OAS simplifié : ajuste le prix marché de la valeur optionnelle approximative.
    Callable : option émetteur => prix marché + valeur option.
    Puttable / convertible : option investisseur => prix marché - valeur option.
    """
    if cf is None or cf.empty or market_dirty <= 0 or option_value <= 0:
        return np.nan
    adjusted = market_dirty
    if option_type == "Obligation callable simplifiée":
        adjusted = market_dirty + option_value
    elif option_type in ["Obligation puttable simplifiée", "Obligation convertible simplifiée"]:
        adjusted = max(market_dirty - option_value, 1e-8)
    else:
        return np.nan
    return solve_zspread(cf, adjusted, compounding)


def _curve_has_valid_points(curve: pd.DataFrame) -> bool:
    if curve is None or curve.empty or "taux_moyen_pondere" not in curve.columns:
        return False
    rates = pd.to_numeric(curve["taux_moyen_pondere"], errors="coerce")
    if not rates.notna().any():
        return False
    if "days_to_maturity" in curve.columns:
        days = pd.to_numeric(curve["days_to_maturity"], errors="coerce")
        return bool((rates.notna() & days.notna() & (days > 0)).any())
    if "tenor_years" in curve.columns:
        ten = pd.to_numeric(curve["tenor_years"], errors="coerce")
        return bool((rates.notna() & ten.notna() & (ten > 0)).any())
    return True


def _curve_all_rates_near_zero(curve: pd.DataFrame, threshold: float = 0.0001) -> bool:
    """Alerte non bloquante : une courbe BAM entièrement à ~0% est suspecte."""
    if curve is None or curve.empty or "taux_moyen_pondere" not in curve.columns:
        return False
    rates = pd.to_numeric(curve["taux_moyen_pondere"], errors="coerce").dropna()
    if rates.empty:
        return False
    return bool((rates.abs() < threshold).all())


def compute_metrics(inputs: BondInputs, curve: pd.DataFrame, custom_schedule: Optional[pd.DataFrame] = None,
                    variable_rates_table: Optional[pd.DataFrame] = None) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any]]:
    # V30 : ne jamais valoriser silencieusement avec une courbe vide à 0 %.
    # Seul le mode YTM manuel peut fonctionner sans courbe, car le taux est fourni.
    if not _curve_has_valid_points(curve) and not (inputs.pricing_mode == "YTM fourni / gérant" and inputs.manual_ytm_rate > 0):
        raise ValueError("Courbe BAM absente ou inexploitable : valorisation bloquée pour éviter un pricing à 0 %.")

    cf = build_cashflows(inputs, curve, custom_schedule=custom_schedule, variable_rates_table=variable_rates_table)
    schedule = generate_coupon_schedule(inputs)
    if custom_schedule is not None and not custom_schedule.empty:
        accrued = compute_accrued_interest_from_custom_schedule(inputs, cf, curve, variable_rates_table, custom_schedule=custom_schedule)
    else:
        accrued = compute_accrued_interest(inputs, schedule, curve, variable_rates_table)

    dirty_dcf = price_from_cf(cf, 0.0, inputs.compounding, net=False)
    dirty_net_dcf = price_from_cf(cf, 0.0, inputs.compounding, net=True)
    dirty = dirty_dcf
    dirty_net = dirty_net_dcf

    ammc = ammc_price(inputs, curve, cf, shift_bps=0.0)
    if custom_schedule is None and ammc.get("applicable", False):
        dirty = float(ammc["dirty"])
        dirty_net = float(ammc.get("dirty_net", dirty_net_dcf))

    if inputs.type == "Obligation perpétuelle":
        long_t = max(curve["tenor_years"].max(), 1.0) if curve is not None and not curve.empty else 30.0
        long_rate = interpolate_zero_rate(long_t, curve, inputs.interpolation_method, round_result=inputs.round_interpolated_rate)
        required = max(taux_courbe_arrondi_plus_spread(long_rate, spread_total_bps(inputs) / 10000.0, 0.0, inputs.round_interpolated_rate), 1e-8)
        annual_coupon = inputs.nominal * inputs.coupon_rate
        dirty = annual_coupon / required
        dirty_net = annual_coupon * (1.0 - inputs.tax_rate) / required

    if inputs.pricing_mode == "YTM fourni / gérant" and inputs.manual_ytm_rate > 0:
        if inputs.type == "BDT / zéro coupon court terme":
            dirty = price_short_term_from_ytm(inputs, inputs.manual_ytm_rate, net=False)
            dirty_net = price_short_term_from_ytm(inputs, inputs.manual_ytm_rate, net=True)
        else:
            dirty = price_from_cf_flat_yield(cf, inputs.manual_ytm_rate, inputs.compounding, net=False)
            dirty_net = price_from_cf_flat_yield(cf, inputs.manual_ytm_rate, inputs.compounding, net=True)

    clean = dirty - accrued["accrued_interest"]
    clean_net = dirty_net - accrued["accrued_interest"] * (1.0 - inputs.tax_rate)

    # Prix DCF pur avant ajustement optionnel. Il sert au YTM économique du titre ;
    # l'option value est ensuite reportée séparément dans dirty/clean/OAS.
    dirty_before_option = dirty
    dirty_net_before_option = dirty_net

    option_value = inputs.nominal * inputs.option_value_pct
    if inputs.type == "Obligation callable simplifiée":
        dirty -= option_value
        dirty_net -= option_value
        clean -= option_value
        clean_net -= option_value
    elif inputs.type == "Obligation puttable simplifiée":
        dirty += option_value
        dirty_net += option_value
        clean += option_value
        clean_net += option_value

    conversion_ratio = np.nan
    conversion_value = np.nan
    if inputs.type == "Obligation convertible simplifiée":
        if inputs.conversion_ratio_manual > 0:
            conversion_ratio = inputs.conversion_ratio_manual
        elif inputs.conversion_price > 0:
            conversion_ratio = inputs.nominal / inputs.conversion_price
        else:
            conversion_ratio = 0.0
        conversion_value = conversion_ratio * inputs.stock_price
        time_value = inputs.nominal * inputs.extra_option_time_value_pct
        dirty = max(dirty, conversion_value) + time_value
        dirty_net = max(dirty_net, conversion_value) + time_value
        clean = dirty - accrued["accrued_interest"]
        clean_net = dirty_net - accrued["accrued_interest"] * (1.0 - inputs.tax_rate)

    sens_shift_bps = 10.0
    sens_shift_dec = sens_shift_bps / 10000.0
    if inputs.type == "Obligation perpétuelle":
        p0_for_sens = dirty
        long_t = max(curve["tenor_years"].max(), 1.0) if curve is not None and not curve.empty and "tenor_years" in curve.columns else 30.0
        long_rate = interpolate_zero_rate(long_t, curve, inputs.interpolation_method, round_result=inputs.round_interpolated_rate)
        base_spread = spread_total_bps(inputs) / 10000.0
        r_up = max(taux_courbe_arrondi_plus_spread(long_rate, base_spread, sens_shift_bps / 10000.0, inputs.round_interpolated_rate), 1e-8)
        r_dn = max(taux_courbe_arrondi_plus_spread(long_rate, base_spread, -sens_shift_bps / 10000.0, inputs.round_interpolated_rate), 1e-8)
        annual_coupon = inputs.nominal * inputs.coupon_rate
        p_up = annual_coupon / r_up
        p_dn = annual_coupon / r_dn
    elif custom_schedule is None and ammc.get("applicable", False):
        p0_for_sens = dirty
        p_up = float(ammc_price(inputs, curve, cf, shift_bps=sens_shift_bps).get("dirty", np.nan))
        p_dn = float(ammc_price(inputs, curve, cf, shift_bps=-sens_shift_bps).get("dirty", np.nan))
        if pd.isna(p_up) or pd.isna(p_dn):
            p0_for_sens = price_from_cf(cf, 0.0, inputs.compounding, net=False)
            p_up = price_from_cf(cf, sens_shift_bps, inputs.compounding, net=False)
            p_dn = price_from_cf(cf, -sens_shift_bps, inputs.compounding, net=False)
    else:
        p0_for_sens = dirty
        p_up = price_from_cf(cf, sens_shift_bps, inputs.compounding, net=False)
        p_dn = price_from_cf(cf, -sens_shift_bps, inputs.compounding, net=False)

    pvbp = (p_dn - p_up) / (2.0 * sens_shift_bps)
    duration = (p_dn - p_up) / (2.0 * max(p0_for_sens, 1e-12) * sens_shift_dec)
    convexity = (p_dn + p_up - 2.0 * p0_for_sens) / (max(p0_for_sens, 1e-12) * (sens_shift_dec ** 2))
    if inputs.pricing_mode == "YTM fourni / gérant" and inputs.manual_ytm_rate > 0:
        ytm = inputs.manual_ytm_rate
    else:
        # V25 : même en mode "Taux unique interpolé à maturité", le champ YTM
        # est toujours l'IRR résolue sur les cash-flows et le prix affiché.
        # Le taux unique appliqué reste disponible séparément dans
        # `taux_unique_applique` / l'export détaillé.
        ytm_price = dirty_before_option if inputs.type in ["Obligation callable simplifiée", "Obligation puttable simplifiée", "Obligation convertible simplifiée"] else dirty
        ytm = solve_ytm(cf, ytm_price, inputs.compounding)

    market_dirty = np.nan
    zspread_market_bps = np.nan
    zspread_residuel_bps = np.nan
    if inputs.use_market_price and not pd.isna(inputs.market_clean_price_pct) and inputs.market_clean_price_pct > 0:
        market_clean = inputs.nominal * inputs.market_clean_price_pct
        market_dirty = market_clean + accrued["accrued_interest"]
        # V26 : `zspread_market_bps` = spread total vs courbe pure BAM/ZC.
        # L'ancien calcul est conservé sous `zspread_residuel_bps`.
        zspread_residuel_bps = solve_zspread(cf, market_dirty, inputs.compounding)
        zspread_market_bps = solve_zspread_total(cf, market_dirty, inputs.compounding)

    option_value_for_oas = inputs.nominal * inputs.option_value_pct
    oas_bps = option_adjusted_spread_approx(cf, market_dirty, option_value_for_oas, inputs.compounding, inputs.type)

    max_yf_coupon = float(cf["yf_coupon"].dropna().max()) if cf is not None and not cf.empty and "yf_coupon" in cf.columns and not cf["yf_coupon"].dropna().empty else np.nan
    first_coupon_yf = float(cf["yf_coupon"].dropna().iloc[0]) if cf is not None and not cf.empty and "yf_coupon" in cf.columns and not cf["yf_coupon"].dropna().empty else np.nan
    coupon_long_count = int(cf["coupon_long_flag"].fillna(False).sum()) if cf is not None and not cf.empty and "coupon_long_flag" in cf.columns else 0
    coupon_long_non_confirme_count = int(cf["coupon_long_non_confirme"].fillna(False).sum()) if cf is not None and not cf.empty and "coupon_long_non_confirme" in cf.columns else 0
    amortissement_principal_gap = np.nan
    amortissement_principal_sum = np.nan
    amortissement_crd_initial_calcule = np.nan
    if inputs.type == "Obligation amortissable" and cf is not None and not cf.empty and "principal" in cf.columns and "capital_debut" in cf.columns:
        amortissement_crd_initial_calcule = float(cf["capital_debut"].dropna().iloc[0]) if not cf["capital_debut"].dropna().empty else np.nan
        amortissement_principal_sum = float(cf["principal"].fillna(0.0).sum())
        amortissement_principal_gap = amortissement_crd_initial_calcule - amortissement_principal_sum if not pd.isna(amortissement_crd_initial_calcule) else np.nan
    first_coupon_brut = float(cf["coupon_brut"].iloc[0]) if cf is not None and not cf.empty and "coupon_brut" in cf.columns else np.nan
    frn_clean_gap_to_par = np.nan
    if inputs.type == "Obligation à taux révisable / variable" and inputs.nominal:
        frn_clean_gap_to_par = (clean / inputs.nominal) - 1.0

    taux_actualisation_moyen_pv = np.nan
    taux_zc_moyen_pv = np.nan
    taux_ammc_export = np.nan
    methode_taux_export = "taux actualisation moyen"
    taux_premier_flux_principal = np.nan
    taux_zc_premier_flux_principal = np.nan
    date_premier_flux_principal = pd.NaT
    taux_dernier_flux = np.nan
    taux_zc_dernier_flux = np.nan
    if cf is not None and not cf.empty:
        w = np.maximum(cf["pv_brut"].fillna(0.0), 1e-12) if "pv_brut" in cf.columns else np.ones(len(cf))
        if "taux_actualisation" in cf.columns and not cf["taux_actualisation"].dropna().empty:
            taux_actualisation_moyen_pv = float(np.average(cf["taux_actualisation"].ffill().bfill(), weights=w))
        if "taux_zc_reconstitue" in cf.columns and not cf["taux_zc_reconstitue"].dropna().empty:
            zc_series = cf["taux_zc_reconstitue"].fillna(cf.get("taux_zero_interpole", cf["taux_zc_reconstitue"]))
            taux_zc_moyen_pv = float(np.average(zc_series.ffill().bfill(), weights=w))
        if inputs.type == "Obligation amortissable" and cf is not None and not cf.empty:
            principal_mask = pd.to_numeric(cf.get("principal", 0.0), errors="coerce").fillna(0.0) > 1e-9
            if principal_mask.any():
                first_principal_row = cf.loc[principal_mask].iloc[0]
                taux_premier_flux_principal = float(first_principal_row.get("taux_actualisation", np.nan))
                taux_zc_premier_flux_principal = float(first_principal_row.get("taux_zc_reconstitue", np.nan))
                date_premier_flux_principal = first_principal_row.get("date_flux", pd.NaT)
            if "taux_actualisation" in cf.columns and not cf["taux_actualisation"].dropna().empty:
                taux_dernier_flux = float(cf["taux_actualisation"].dropna().iloc[-1])
            if "taux_zc_reconstitue" in cf.columns and not cf["taux_zc_reconstitue"].dropna().empty:
                taux_zc_dernier_flux = float(cf["taux_zc_reconstitue"].dropna().iloc[-1])

        if inputs.type == "Obligation amortissable":
            # V23.1 : pour les amortissables, l'export synthétique affiche le taux du
            # premier flux avec remboursement de principal. Le dernier flux et la moyenne PV
            # restent disponibles dans des colonnes distinctes pour audit.
            # Libellé historique conservé pour audit/tests : ZC reconstitué + spread (dernier flux).
            curve_label_export = normalize_amortissable_curve_type(getattr(inputs, "amortissable_curve_type", "Bootstrap ZC"))
            if not pd.isna(taux_premier_flux_principal):
                taux_ammc_export = taux_premier_flux_principal
                methode_taux_export = f"{curve_label_export} + spread (1er flux principal)"
            elif not pd.isna(taux_actualisation_moyen_pv):
                taux_ammc_export = taux_actualisation_moyen_pv
                methode_taux_export = f"{curve_label_export} + spread (moyenne PV)"
        else:
            if not pd.isna(ammc.get("tr_ammc", np.nan)):
                taux_ammc_export = float(ammc.get("tr_ammc", np.nan))
                methode_taux_export = "AMMC tr"
            else:
                taux_ammc_export = taux_actualisation_moyen_pv
                methode_taux_export = "taux actualisation moyen"

    metrics = {
        "id": inputs.id,
        "emetteur": inputs.emetteur,
        "type": inputs.type,
        "date_echeance": inputs.maturity_date,
        "nominal": inputs.nominal,
        "quantite": inputs.quantity,
        "coupon": inputs.coupon_rate,
        "spread_total_bps": spread_total_bps(inputs),
        "spread_bps": spread_total_bps(inputs),
        "dirty_price": dirty,
        "clean_price": clean,
        "dirty_price_dcf": dirty_dcf,
        "prix_ammc": float(ammc["dirty"]) if ammc.get("applicable", False) else np.nan,
        "prix_net_ammc": float(ammc.get("dirty_net", np.nan)) if ammc.get("applicable", False) else np.nan,
        "ecart_app_vs_dcf": dirty - dirty_dcf,
        "formule_ammc": ammc.get("formule", ""),
        "methode_pricing_active": (
            "YTM fourni / gérant"
            if inputs.pricing_mode == "YTM fourni / gérant" and inputs.manual_ytm_rate > 0
            else (
                "Taux unique interpolé à maturité"
                if inputs.pricing_mode == "Taux unique interpolé à maturité"
                else ("AMMC réglementaire" if ammc.get("applicable", False) and custom_schedule is None else "DCF zéro-coupon par flux")
            )
        ),
        "mode_pricing": inputs.pricing_mode,
        "arrondi_taux_interpole": inputs.round_interpolated_rate,
        "taux_ytm_fourni": inputs.manual_ytm_rate,
        "taux_ammc_export": taux_ammc_export,
        "taux_actualisation_moyen_pv": taux_actualisation_moyen_pv,
        "taux_zc_moyen_pv": taux_zc_moyen_pv,
        "methode_taux_export": methode_taux_export,
        "methode_bootstrap_zc": inputs.bootstrap_method_zc,
        "type_courbe_amortissable": (inputs.amortissable_curve_type if inputs.type == "Obligation amortissable" else ""),
        "frequence_amortissement": inputs.amortization_frequency,
        "extrapolation_courbe": (bool(cf["extrapolation_courbe"].fillna(False).any()) if cf is not None and not cf.empty and "extrapolation_courbe" in cf.columns else False),
        "courbe_dates_melangees": (bool(cf["courbe_dates_melangees"].fillna(False).any()) if cf is not None and not cf.empty and "courbe_dates_melangees" in cf.columns else False),
        "courbe_taux_zero_suspect": _curve_all_rates_near_zero(curve),
        "courbe_taux_zero_message": ("Courbe BAM suspecte : tous les taux sont proches de 0 %. Vérifiez le parsing du fichier." if _curve_all_rates_near_zero(curve) else ""),
        "courbe_max_days": (float(cf["courbe_max_days"].dropna().iloc[0]) if cf is not None and not cf.empty and "courbe_max_days" in cf.columns and not cf["courbe_max_days"].dropna().empty else np.nan),
        "max_jours_flux": (float(cf["jours_flux_actualisation"].max()) if cf is not None and not cf.empty and "jours_flux_actualisation" in cf.columns else np.nan),
        "taux_premier_flux_principal": taux_premier_flux_principal,
        "taux_zc_premier_flux_principal": taux_zc_premier_flux_principal,
        "date_premier_flux_principal": date_premier_flux_principal,
        "taux_dernier_flux": taux_dernier_flux,
        "taux_zc_dernier_flux": taux_zc_dernier_flux,
        "taux_interpole_maturite": (float(cf["taux_interpole_maturite"].dropna().iloc[0]) if cf is not None and not cf.empty and "taux_interpole_maturite" in cf.columns and not cf["taux_interpole_maturite"].dropna().empty else np.nan),
        "taux_unique_applique": (float(cf["taux_unique_applique"].dropna().iloc[0]) if cf is not None and not cf.empty and "taux_unique_applique" in cf.columns and not cf["taux_unique_applique"].dropna().empty else np.nan),
        "maroclear_coupon_dates_count": len(inputs.maroclear_coupon_dates),
        "taux_ammc": ammc.get("tr_ammc", np.nan),
        "premier_pilier_jours": ammc.get("premier_pilier_jours", np.nan),
        "article_6_3_controle": ammc.get("article_6_3_controle", ""),
        "article_6_3_message": ammc.get("article_6_3_message", ""),
        "article_7_prime_mode": "Prime manuelle saisie" if abs(spread_total_bps(inputs)) > 1e-12 else "Aucune prime saisie",
        "article_7_prime_bps": spread_total_bps(inputs),
        "spread_unique_override_actif": bool((not pd.isna(inputs.spread_bps)) and abs(float(inputs.spread_bps)) > 1e-12),
        "spread_decompose_bps": spread_decomposed_bps(inputs),
        "spread_conflit_message": spread_conflict_message(inputs),
        "frn_reset_proxy_warning": ("Proxy reset-at-par : spread non nul, la valeur au reset peut différer du pair." if inputs.type == "Obligation à taux révisable / variable" and inputs.variable_projection_mode == "FRN par au prochain reset recommandé" and abs(spread_total_bps(inputs)) > 1e-12 else ""),
        "article_7_message": "La courbe de prime par émetteur n'est pas automatiquement construite ; le spread saisi est utilisé comme prime." if abs(spread_total_bps(inputs)) > 1e-12 else "Aucune prime de risque/liquidité saisie.",
        "first_coupon_long_detected": ammc.get("first_coupon_long_detected", False),
        "first_coupon_long_days": ammc.get("first_coupon_long_days", np.nan),
        "first_coupon_long_amount": ammc.get("first_coupon_long_amount", np.nan),
        "coupon_unitaire_ammc": inputs.nominal * inputs.coupon_rate / max(inputs.frequency, 1) if is_fixed_infine_type(inputs) else np.nan,
        "capital_restant_du_accrual": accrued.get("accrual_base", inputs.nominal),
        "capital_restant_du_manuel": inputs.capital_restant_du_manuel,
        "crd_manuel_pilote_cashflows": bool(inputs.type == "Obligation amortissable" and inputs.capital_restant_du_manuel > 0),
        "conformite_ammc": ammc.get("conformite_ammc", ""),
        "message_conformite": ammc.get("message_conformite", ""),
        "nature_ligne": inputs.nature_ligne,
        "ligne_posterieure_auto_detectee": ammc.get("ligne_posterieure_auto_detectee", False),
        "Mi_jours": ammc.get("Mi_jours", np.nan),
        "Mr_jours": ammc.get("Mr_jours", np.nan),
        "nj_jours": ammc.get("nj_jours", np.nan),
        "dirty_price_net": dirty_net,
        "clean_price_net": clean_net,
        "dirty_pct_nominal": dirty / inputs.nominal if inputs.nominal else np.nan,
        "clean_pct_nominal": clean / inputs.nominal if inputs.nominal else np.nan,
        "interets_courus": accrued["accrued_interest"],
        "ytm": ytm,
        "zspread_market_bps": zspread_market_bps,
        "zspread_residuel_bps": zspread_residuel_bps,
        "base_actualisation_effective": effective_discount_basis(inputs),
        "oas_bps": oas_bps,
        "duration_modifiee": duration,
        "convexite": convexity,
        "pvbp": pvbp,
        "dv01": pvbp,
        "valeur_position_dirty": dirty * inputs.quantity,
        "valeur_position_clean": clean * inputs.quantity,
        "interets_courus_position": accrued["accrued_interest"] * inputs.quantity,
        "pvbp_position": pvbp * inputs.quantity,
        "market_dirty_value": market_dirty,
        "max_yf_coupon": max_yf_coupon,
        "first_coupon_yf": first_coupon_yf,
        "coupon_long_count": coupon_long_count,
        "coupon_long_non_confirme_count": coupon_long_non_confirme_count,
        "autoriser_coupon_long_contractuel": inputs.allow_long_coupon_contractual,
        "amortissement_crd_initial_calcule": amortissement_crd_initial_calcule,
        "amortissement_principal_sum": amortissement_principal_sum,
        "amortissement_principal_gap": amortissement_principal_gap,
        "first_coupon_brut": first_coupon_brut,
        "date_jouissance": inputs.accrual_start_date,
        "date_premier_coupon": inputs.first_coupon_date,
        "date_coupon_precedent_saisi": inputs.manual_previous_coupon_date,
        "date_prochain_coupon_saisi": inputs.manual_next_coupon_date,
        "mode_calendrier_coupon": inputs.coupon_schedule_mode,
        "mode_projection_variable": inputs.variable_projection_mode,
        "frn_ecart_clean_au_pair": frn_clean_gap_to_par,
        "date_dernier_fixing": inputs.last_fixing_date,
        "date_prochain_fixing": inputs.next_fixing_date,
        "conversion_ratio": conversion_ratio,
        "conversion_value": conversion_value,
        "sensibilite_option_note": "Sensibilité indicative hors modèle optionnel complet" if inputs.type in ["Obligation callable simplifiée", "Obligation puttable simplifiée", "Obligation convertible simplifiée"] else "",
    }
    # Statut de conformité pour flux personnalisés et structures hors formules standards.
    if custom_schedule is not None and not custom_schedule.empty:
        metrics["conformite_ammc"] = "Conforme avec échéancier utilisateur"
        metrics["message_conformite"] = "Prix calculé sur les flux saisis/confirmés par l'utilisateur."
    if inputs.type == "Obligation amortissable" and custom_schedule is None:
        metrics["conformite_ammc"] = "Non conforme — échéancier contractuel requis"
        metrics["message_conformite"] = "Obligation amortissable : uploadez/confirmez l'échéancier contractuel réel avant toute valorisation réglementaire. Le calcul affiché est indicatif."
    if inputs.type == "Obligation amortissable":
        if inputs.amortization_mode == "Différé d’amortissement / CRD obligatoire" and not (inputs.capital_restant_du_manuel and inputs.capital_restant_du_manuel > 0):
            metrics["conformite_ammc"] = "Non conforme — CRD manuel obligatoire"
            metrics["message_conformite"] = "Différé d’amortissement détecté/saisi : le CRD manuel ou l’échéancier contractuel est obligatoire."
        elif not pd.isna(amortissement_principal_gap) and abs(amortissement_principal_gap) > 0.01:
            metrics["conformite_ammc"] = "Non conforme — somme amortissements ≠ CRD"
            metrics["message_conformite"] = "La somme des principaux futurs ne rembourse pas le CRD calculé. Vérifiez différé, CRD manuel ou échéancier contractuel."
    if coupon_long_non_confirme_count > 0:
        metrics["conformite_ammc"] = "Non conforme — coupon long non confirmé"
        metrics["message_conformite"] = "Coupon long détecté (> période normale × 1,10). Confirmez le coupon long contractuel ou corrigez le calendrier/échéancier."

    return metrics, cf, accrued
