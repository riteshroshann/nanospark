"""
Generate a synthetic (but realistic-looking) retail sales CSV.
Deterministic: same seed -> same file. ~5k rows, ~350 KB.
A small fraction of rows is deliberately dirty (missing / invalid values)
so that the cleaning step in sales.py has something to do.

    python gen_sales.py            # writes data/sales.csv
"""
import csv, random, datetime, os, sys

random.seed(1337)
# python gen_sales.py               -> data/sales.csv (5,000 rows, committed)
# python gen_sales.py 1000000 PATH  -> a big copy for benchmarking (not committed)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/sales.csv"

# product -> (category, base unit price in INR)
PRODUCTS = {
    "Laptop":            ("Electronics", 54999), "Smartphone":       ("Electronics", 18999),
    "Wireless Earbuds":  ("Electronics", 2499),  "Smartwatch":       ("Electronics", 4999),
    "LED TV 43in":       ("Electronics", 27999), "Bluetooth Speaker":("Electronics", 1999),
    "Office Chair":      ("Furniture", 7499),    "Study Table":      ("Furniture", 5999),
    "Bookshelf":         ("Furniture", 3999),    "Sofa 3-Seater":    ("Furniture", 24999),
    "Basmati Rice 5kg":  ("Grocery", 649),       "Olive Oil 1L":     ("Grocery", 899),
    "Green Tea 100pk":   ("Grocery", 399),       "Almonds 500g":     ("Grocery", 549),
    "Running Shoes":     ("Apparel", 3499),      "Denim Jacket":     ("Apparel", 2799),
    "Cotton T-Shirt":    ("Apparel", 599),       "Kurta Set":        ("Apparel", 1899),
    "Mixer Grinder":     ("Home & Kitchen", 3299), "Air Fryer":      ("Home & Kitchen", 6499),
    "Pressure Cooker":   ("Home & Kitchen", 1899), "Water Purifier": ("Home & Kitchen", 11999),
}
# store -> popularity weight
STORES = {"Mumbai": 5, "Delhi": 5, "Bengaluru": 4, "Chennai": 3, "Hyderabad": 3,
          "Kolkata": 2, "Pune": 2, "Coimbatore": 1}
# cheap things sell more often
WEIGHTS = [1.0 / (p ** 0.35) for _, p in PRODUCTS.values()]

start = datetime.date(2025, 1, 1)
rows = []
for i in range(1, N + 1):
    name = random.choices(list(PRODUCTS), weights=WEIGHTS)[0]
    cat, base = PRODUCTS[name]
    store = random.choices(list(STORES), weights=list(STORES.values()))[0]
    qty = random.choices([1, 2, 3, 4, 5, 6, 8, 10], weights=[40, 25, 12, 8, 6, 4, 3, 2])[0]
    price = round(base * random.uniform(0.9, 1.1), 2)          # small price noise / discounts
    date = start + datetime.timedelta(days=random.randint(0, 364))
    row = [f"T{i:05d}", name, cat, store, qty, price, date.isoformat()]

    # ~3% dirty rows
    r = random.random()
    if r < 0.008:   row[4] = ""                     # missing quantity
    elif r < 0.014: row[5] = ""                     # missing price
    elif r < 0.018: row[3] = ""                     # missing store
    elif r < 0.022: row[4] = -qty                   # invalid negative quantity
    elif r < 0.026: row[5] = "N/A"                  # non-numeric price
    elif r < 0.030: row[6] = "2025-13-45"           # invalid date
    rows.append(row)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["TransactionID", "ProductName", "Category", "StoreLocation",
                "QuantitySold", "UnitPrice", "TransactionDate"])
    w.writerows(rows)
print(f"wrote {len(rows):,} rows to {OUT} ({os.path.getsize(OUT)/1024:.0f} KB)")
