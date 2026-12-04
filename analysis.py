"""
SafeCheck CUNY - Step 1: Data analysis
Run:  python analysis.py
Needs in data/: nypd_fraud.csv, dcwp_complaints.csv, broadband_zip.csv
Writes charts, a map and summary tables to outputs/
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "data"
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
findings = []  # plain-language findings for your slides


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print(f"  saved outputs/{name}")


# ---------------------------------------------------------------
# 1. NYPD fraud complaints
# ---------------------------------------------------------------
print("\n=== NYPD fraud complaints ===")
nypd = pd.read_csv(os.path.join(DATA, "nypd_fraud.csv"), low_memory=False)
nypd.columns = [c.lower() for c in nypd.columns]
nypd["rpt_dt"] = pd.to_datetime(nypd["rpt_dt"], errors="coerce")
nypd = nypd.dropna(subset=["rpt_dt"])
print(f"rows: {len(nypd):,}   report dates: {nypd.rpt_dt.min().date()} to {nypd.rpt_dt.max().date()}")

# Monthly trend (by report date - more reliable than occurrence date)
monthly = nypd.set_index("rpt_dt").resample("MS").size()
# drop the last month only if it's incomplete, so the line doesn't fake a drop
last_day = nypd.rpt_dt.max()
if len(monthly) > 1 and last_day < (last_day + pd.offsets.MonthEnd(0)).normalize():
    monthly = monthly.iloc[:-1]
fig, ax = plt.subplots(figsize=(10, 4))
monthly.plot(ax=ax, color="#2b6cb0")
ax.set_title("NYPD fraud & identity-theft complaints per month")
ax.set_ylabel("complaints")
ax.set_xlabel("")
save(fig, "01_nypd_fraud_monthly.png")

# By borough
boro = nypd["boro_nm"].fillna("UNKNOWN").value_counts()
boro = boro[~boro.index.str.upper().isin(["(NULL)", "UNKNOWN", ""])]
fig, ax = plt.subplots(figsize=(7, 4))
boro.sort_values().plot.barh(ax=ax, color="#2b6cb0")
ax.set_title("Fraud complaints by borough")
save(fig, "02_nypd_fraud_by_borough.png")
findings.append(f"{boro.index[0].title()} has the most fraud complaints ({boro.iloc[0]:,} of {boro.sum():,}).")

# Fraud types
types = nypd["pd_desc"].fillna("UNKNOWN").value_counts().head(10)
fig, ax = plt.subplots(figsize=(9, 5))
types.sort_values().plot.barh(ax=ax, color="#2b6cb0")
ax.set_title("Top 10 fraud complaint types (NYPD)")
save(fig, "03_nypd_fraud_types.png")
types.to_csv(os.path.join(OUT, "nypd_top_fraud_types.csv"))

# Victim age - are students' age groups hit?
if "vic_age_group" in nypd.columns:
    valid_ages = ["<18", "18-24", "25-44", "45-64", "65+"]
    ages = nypd["vic_age_group"].value_counts().reindex(valid_ages).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ages.plot.bar(ax=ax, color=["#a0aec0", "#e53e3e", "#a0aec0", "#a0aec0", "#a0aec0"])
    ax.set_title("Fraud victims by age group (18-24 highlighted)")
    ax.set_xlabel("")
    save(fig, "04_nypd_victim_age.png")
    share = ages["18-24"] / ages.sum() * 100 if ages.sum() else 0
    findings.append(f"Victims aged 18-24 (typical college age) make up {share:.1f}% of fraud complaints with a known age.")

# Heat map
try:
    import folium
    from folium.plugins import HeatMap
    pts = nypd[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce").dropna()
    pts = pts[(pts.latitude.between(40.4, 41.0)) & (pts.longitude.between(-74.3, -73.6))]
    if len(pts) > 30000:
        pts = pts.sample(30000, random_state=1)

    m = folium.Map(location=[40.71, -73.95], zoom_start=11, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Gray map").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri, Maxar", name="Satellite").add_to(m)
    HeatMap(pts.values.tolist(), radius=8, blur=10, name="Fraud complaints").add_to(m)

    campuses = {
        "BMCC": (40.7187, -74.0119), "Baruch": (40.7402, -73.9834),
        "John Jay": (40.7705, -73.9887), "City Tech": (40.6955, -73.9874),
        "Hunter": (40.7685, -73.9647), "City College": (40.8200, -73.9493),
        "Lehman": (40.8730, -73.8941), "Queens College": (40.7366, -73.8170),
        "Brooklyn College": (40.6311, -73.9524), "CSI": (40.6020, -74.1500),
    }
    for name, (lat, lon) in campuses.items():
        folium.CircleMarker(
            [lat, lon], radius=9, color="white", weight=3,
            fill=True, fill_color="#2563eb", fill_opacity=1,
            tooltip=folium.Tooltip(f"🎓 {name}", permanent=True, direction="right"),
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(os.path.join(OUT, "05_fraud_heatmap.html"))
    print("  saved outputs/05_fraud_heatmap.html (open in a browser)")
except ImportError:
    print("  (pip install folium for the heat map)")


# ---------------------------------------------------------------
# 2. DCWP consumer complaints
# ---------------------------------------------------------------
print("\n=== DCWP consumer complaints ===")
dcwp = pd.read_csv(os.path.join(DATA, "dcwp_complaints.csv"), low_memory=False, dtype=str)
# The CSV export uses display names ("Intake Date"); the API uses field names (intake_date). Handle both.
dcwp.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in dcwp.columns]
dcwp["intake_date"] = pd.to_datetime(dcwp["intake_date"], errors="coerce")
dcwp["zip"] = dcwp["postcode"].astype(str).str.extract(r"(\d{5})")[0]
print(f"rows: {len(dcwp):,}   intake dates: {dcwp.intake_date.min().date()} to {dcwp.intake_date.max().date()}")

yearly = dcwp.dropna(subset=["intake_date"]).groupby(dcwp.intake_date.dt.year).size()
fig, ax = plt.subplots(figsize=(8, 4))
yearly.plot.bar(ax=ax, color="#dd6b20")
ax.set_title("DCWP consumer complaints per year")
ax.set_xlabel("")
save(fig, "06_dcwp_yearly.png")

for col, fname, title in [("complaint_code", "07_dcwp_complaint_codes.png", "Top complaint codes (DCWP)"),
                          ("business_category", "08_dcwp_business_categories.png", "Top business categories (DCWP)")]:
    if col in dcwp.columns:
        top = dcwp[col].fillna("UNKNOWN").value_counts().head(12)
        fig, ax = plt.subplots(figsize=(9, 5))
        top.sort_values().plot.barh(ax=ax, color="#dd6b20")
        ax.set_title(title)
        save(fig, fname)
        top.to_csv(os.path.join(OUT, f"dcwp_top_{col}.csv"))

if "refund_amount" in dcwp.columns:
    refunds = pd.to_numeric(dcwp["refund_amount"], errors="coerce").sum()
    findings.append(f"DCWP complaints led to about ${refunds:,.0f} in refunds to consumers.")


# ---------------------------------------------------------------
# 3. Join: complaints per ZIP vs. internet access
# ---------------------------------------------------------------
print("\n=== ZIP join: complaints vs broadband ===")
bb = pd.read_csv(os.path.join(DATA, "broadband_zip.csv"))
bb.columns = [c.strip().lower() for c in bb.columns]
# CSV export headers are long display names; map them to API field names if needed
rename = {
    "zip code": "zip_code",
    "no internet access (percentage of households)": "no_internet_access_percentage",
    "home broadband adoption (percentage of households)": "home_broadband_adoption",
    "public wi-fi count": "public_wi_fi_count",
    "public computer center count": "public_computer_center_count",
}
bb = bb.rename(columns=rename)
bb["zip"] = bb["zip_code"].astype(str).str.extract(r"(\d{5})")[0]

zip_counts = dcwp.dropna(subset=["zip"]).groupby("zip").size().rename("dcwp_complaints")
merged = bb.merge(zip_counts, on="zip", how="left").fillna({"dcwp_complaints": 0})
merged.to_csv(os.path.join(OUT, "zip_merged.csv"), index=False)
print(f"ZIPs in broadband data: {len(bb)}   ZIPs with DCWP complaints matched: {(merged.dcwp_complaints > 0).sum()}")

x = pd.to_numeric(merged["no_internet_access_percentage"], errors="coerce")
y = merged["dcwp_complaints"]
ok = x.notna()
# Spearman correlation without scipy: rank, then Pearson
rho = x[ok].rank().corr(y[ok].rank())
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(x[ok], y[ok], alpha=0.6, color="#805ad5")
ax.set_xlabel("% households with no internet access")
ax.set_ylabel("DCWP complaints in ZIP")
ax.set_title(f"Complaints vs. no-internet rate by ZIP (Spearman rho = {rho:.2f})")
save(fig, "09_complaints_vs_no_internet.png")
findings.append(f"Correlation between a ZIP's no-internet rate and its DCWP complaint count: rho = {rho:.2f} "
                f"({'weak' if abs(rho) < 0.3 else 'moderate' if abs(rho) < 0.6 else 'strong'}). "
                "Raw counts are not adjusted for population - say so.")

# Priority ZIPs: high no-internet share AND few public Wi-Fi points
merged["no_internet"] = x
wifi = pd.to_numeric(merged.get("public_wi_fi_count"), errors="coerce")
merged["public_wifi"] = wifi
hi_need = merged["no_internet"] >= merged["no_internet"].quantile(0.75)
low_wifi = merged["public_wifi"] <= merged["public_wifi"].quantile(0.50)
priority = merged[hi_need & low_wifi].sort_values("no_internet", ascending=False)
cols = ["zip", "no_internet", "public_wifi", "public_computer_center_count", "dcwp_complaints"]
priority[[c for c in cols if c in priority.columns]].to_csv(os.path.join(OUT, "priority_zips.csv"), index=False)
findings.append(f"{len(priority)} ZIPs are in the top 25% for no internet access AND the bottom half for public Wi-Fi "
                "(see outputs/priority_zips.csv) - target outreach there.")


# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
with open(os.path.join(OUT, "key_findings.txt"), "w") as f:
    for line in findings:
        f.write("- " + line + "\n")
print("\n=== KEY FINDINGS (also in outputs/key_findings.txt) ===")
for line in findings:
    print("-", line)
