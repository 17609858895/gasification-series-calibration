"""Independent gasification compilation of Ascher et al. (Bioresour. Technol. 364 (2022) 128062; GitHub, MIT licence).
Each row carries its source reference, reactor type, bed material, catalyst use and scale.  Converted to the basis of the
main table: composition in wt% of dry feed (S+O+C+H+N+ash = 100) and gas yields in mol per kg dry feed."""
import os, re
import numpy as np, pandas as pd
from common import COMP, DATA, GAS, RAW9, _feed_groups, regime_of
FILE = os.environ.get("ASCHER_XLSX", str(DATA / "20220810_Dataset_Gasification_Ascher.xlsx"))
VM = 0.022414  # m3 mol-1, 0 degC and 1 atm


def study_of(r):
    r = " ".join(str(r).split()).replace("Bariateri", "Baratieri")
    r = re.sub(r"(Fremaux.*, 427)-43\d$|(Fremaux.*, 427)-427$", "Fremaux, Energy Convers. Manag. 2015, 91, 427", r)
    r = re.sub(r"Zhang, Fuel 2017.*", "Zhang, Fuel 2017, 188, 628", r)
    return r


def load_ascher(admissible=True, tol=1.05, verbose=False):
    a = pd.read_excel(FILE, sheet_name="Clean Data"); a["study"] = a.Reference.map(study_of)
    log = [("rows, studies", len(a), a.study.nunique())]
    num = ["C", "H", "N", "S", "O", "feed_ash", "feed_moisture", "temperature", "steam_biomass_ratio", "ER", "H2", "CO", "CO2", "CH4", "gas_yield"]
    a[num] = a[num].apply(pd.to_numeric, errors="coerce")
    d = pd.DataFrame({"T": a.temperature}); f = 1 - a.feed_ash / 100
    tot = a[["C", "H", "N", "S", "O"]].fillna(0).sum(axis=1)
    for c in ["S", "O", "C", "H", "N"]:
        d[c] = a[c].fillna(0) / tot * 100 * f
    d["Ash"] = a.feed_ash
    steam = a.gasifying_agent.astype(str).str.contains("steam"); oxid = a.gasifying_agent.isin(["air", "air + steam", "oxygen"])
    d["SB"] = a.steam_biomass_ratio.where(a.steam_biomass_ratio.notna(), np.where(steam, np.nan, 0.0)).astype(float)
    d["ER"] = a.ER.where(a.ER.notna(), np.where(oxid, np.nan, 0.0)).astype(float)
    dry = 1 - a.feed_moisture / 100
    for g in GAS:
        d[g] = a[g] / 100 * a.gas_yield / VM / dry
    for c in ["study", "gasifying_agent", "reactor_type", "bed_material", "catalyst", "scale", "operating_condition", "feed_type", "feed_moisture", "feed_particle_size"]:
        d[c] = a[c]
    d["bed_material"] = d.bed_material.astype(str).str.strip().replace("nan", "not reported"); d["operating_condition"] = d.operating_condition.fillna("not reported")
    d["src_row"] = a.ID
    k = d[GAS].notna().all(axis=1); log.append(("with gas yield and four gases", k.sum(), d[k].study.nunique())); d = d[k]
    k = d.SB.notna() & d.ER.notna(); log.append(("with S/B and ER stated", k.sum(), d[k].study.nunique())); d = d[k]
    nC = d.C * 10 / 12.011; d["CCE"] = (d.CH4 + d.CO2 + d.CO) / nC
    d["HCE"] = (2 * d.H2 + 4 * d.CH4) / (d.H * 10 / 1.008 + d.SB * 1000 / 18.015 * 2)
    d["admissible"] = (d.CCE <= tol) & (d.HCE <= tol); log.append(("element-balance admissible", d.admissible.sum(), d[d.admissible].study.nunique()))
    if admissible:
        d = d[d.admissible]
    d = d.reset_index(drop=True); d["regime"] = regime_of(d)
    d["feed_group"] = _feed_groups(d); d["feed_id"] = d.groupby(["study", "feed_group"], sort=False).ngroup()
    d["study_id"] = pd.factorize(d.study)[0]; d["cond_id"] = d.groupby(["study"] + RAW9, sort=False).ngroup()
    d["LHV"] = 0.2418 * d.H2 + 0.2830 * d.CO + 0.8026 * d.CH4
    if verbose:
        for x in log: print(*x)
    return d


if __name__ == "__main__":
    from common import load_syngas
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 100)
    d = load_ascher(verbose=True)
    print(d[RAW9 + GAS].describe().round(2).to_string()); print("series", d.feed_id.nunique(), "studies", d.study_id.nunique(), "conditions", d.cond_id.nunique())
    s = d.groupby("feed_id").agg(study=("study", "first"), n=("T", "size"), c=("cond_id", "nunique"), reg=("regime", lambda x: "/".join(sorted(set(x)))), H2=("H2", "mean"), CO=("CO", "mean"), CO2=("CO2", "mean"), CH4=("CH4", "mean"))
    print(s.round(1).to_string()); print("series with >= 4 conditions", (s.c >= 4).sum(), "in studies", s[s.c >= 4].study.nunique())
    m = load_syngas()
    X, Z = m[["O", "C", "H", "N", "Ash"]].to_numpy(), d[["O", "C", "H", "N", "Ash"]].to_numpy()
    D = np.abs(X[:, None] - Z[None]).max(2); hit = [(i, j) for i, j in zip(*np.where(D < 1.5)) if abs(m["T"][i] - d["T"][j]) < 15 and abs(m.SB[i] - d.SB[j]) < .15 and abs(m.ER[i] - d.ER[j]) < .03]
    print("possible shared runs", len(hit), {(m.feed_id[i], d.study[j]) for i, j in hit}); print("feeds within 1.5 wt%", {(int(m.feed_id[i]), d.study[j]) for i, j in zip(*np.where(D < 1.5))})
    for i, j in hit[:20]: print(m.loc[i, RAW9 + GAS].astype(float).round(2).tolist(), "|", d.loc[j, RAW9 + GAS].astype(float).round(2).tolist())
