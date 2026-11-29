"""Fast checks on the committed datasets: shape, schema, and the properties the
assignments rely on. Run with `pytest -q` (no Spark needed)."""
import csv, hashlib, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = lambda *a: os.path.join(ROOT, *a)

def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def test_students():
    r = rows(p("01-rdd", "data", "students.csv"))
    assert len(r) == 16
    assert set(r[0]) == {"id", "name", "department", "semester", "marks"}
    assert len({x["id"] for x in r}) == 16                       # ids unique
    assert all(0 <= float(x["marks"]) <= 100 for x in r)

def test_sales_schema_and_size():
    path = p("02-dataframe", "data", "sales.csv")
    r = rows(path)
    assert len(r) == 5000
    assert list(r[0]) == ["TransactionID", "ProductName", "Category", "StoreLocation",
                          "QuantitySold", "UnitPrice", "TransactionDate"]
    assert os.path.getsize(path) < 10 * 2**20                   # form limit: < 10 MB

def test_sales_has_dirty_rows_to_clean():
    r = rows(p("02-dataframe", "data", "sales.csv"))
    missing = sum(1 for x in r if "" in (x["StoreLocation"], x["QuantitySold"], x["UnitPrice"]))
    assert 50 < missing < 300                                   # ~3% dirty by design

def test_sales_generator_is_deterministic(tmp_path):
    out = tmp_path / "s.csv"
    subprocess.run([sys.executable, p("02-dataframe", "gen_sales.py"), "5000", str(out)], check=True,
                   cwd=p("02-dataframe"), capture_output=True)
    h = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
    assert h(out) == h(p("02-dataframe", "data", "sales.csv"))

def test_pima():
    r = rows(p("03-mllib", "data", "diabetes.csv"))
    assert len(r) == 768
    assert sum(int(x["Outcome"]) for x in r) == 268             # 34.9% positive
    assert sum(1 for x in r if x["Insulin"] == "0") == 374      # the zeros we treat as missing
