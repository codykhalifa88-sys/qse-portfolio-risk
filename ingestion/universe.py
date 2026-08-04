"""The Qatar Exchange universe, with stated sector labels.

Sectors are the exchange's own taxonomy. They matter here as a HYPOTHESIS to
test, not as an input: structure/clustering.py asks whether the return data
recovers this grouping on its own. If clustering reproduces the official
sectors, the taxonomy carries real risk information; if it does not, sector
labels are a poor guide to diversification, which is a finding an allocator
would want.
"""

UNIVERSE = {
    # ticker: (name, stated sector)
    "QNBK.QA": ("Qatar National Bank", "banking"),
    "QIBK.QA": ("Qatar Islamic Bank", "banking"),
    "MARK.QA": ("Masraf Al Rayan", "banking"),
    "CBQK.QA": ("Commercial Bank", "banking"),
    "DHBK.QA": ("Doha Bank", "banking"),
    "QIIK.QA": ("Qatar International Islamic Bank", "banking"),
    "IQCD.QA": ("Industries Qatar", "industrial"),
    "MPHC.QA": ("Mesaieed Petrochemical", "industrial"),
    "QIMD.QA": ("Qatar Industrial Manufacturing", "industrial"),
    "QGTS.QA": ("Nakilat (Gas Transport)", "energy_transport"),
    "QFLS.QA": ("Woqod (Qatar Fuel)", "energy_transport"),
    "GWCS.QA": ("Gulf Warehousing", "energy_transport"),
    "QEWS.QA": ("Qatar Electricity & Water", "utilities"),
    "ORDS.QA": ("Ooredoo", "telecom"),
    "VFQS.QA": ("Vodafone Qatar", "telecom"),
    "BRES.QA": ("Barwa Real Estate", "real_estate"),
    "QATI.QA": ("Qatar Insurance", "insurance"),
    "MERS.QA": ("Al Meera Consumer Goods", "consumer"),
    "BLDN.QA": ("Baladna", "consumer"),
}

SECTORS = sorted({s for _, s in UNIVERSE.values()})
