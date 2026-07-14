import requests
import json
from pathlib import Path

BASE_URL = "http://3.108.8.61:8990"
NAME = 'Kevin Joseph T'
EMAIL = 'kevinjoseph732005@gmail.com'
ROLL_NUMBER = '71762233023'
COLLEGE_NAME = 'Coimbatore Institute of Technology (CIT)'
PRED_PATH = "predictions.json"

def _print_error(resp) -> None:
    print(f"Request failed: {resp.status_code} {resp.reason}")
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        print(resp.text)
        return
    if isinstance(detail, dict):
        print(detail.get("error", "Validation failed"))
        for p in detail.get("problems", []):
            print(f"  - {p}")
    else:
        print(detail)

def submit_predictions(pred_path, name, email, roll_number, college):
    url = f"{BASE_URL}/submit"
    if not Path(pred_path).exists():
        print(f"Error: {pred_path} not found. Please generate predictions first.")
        return {}
        
    with open(pred_path, "rb") as f:
        resp = requests.post(
            url,
            data={"name": name, "email": email,
                  "roll_number": roll_number, "college": college},
            files={"predictions": (pred_path, f, "application/json")},
            timeout=120,
        )
    if not resp.ok:
        _print_error(resp)
        return {}
    return resp.json()

def print_results(result: dict) -> None:
    if not result:
        return
    per_field = result.get("per_field", {})
    headers = ["field", "metric", "f1", "precision", "recall", "exact", "support"]
    rows = []
    for field, m in per_field.items():
        rows.append([field, m["metric"],
                     f'{m["f1"]:.4f}', f'{m["precision"]:.4f}',
                     f'{m["recall"]:.4f}', f'{m["exact"]:.4f}', str(m["support"])])
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    def fmt(cells): return "  ".join(c.ljust(w) for c, w in zip(cells, widths))
    print()
    print(fmt(headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt(r))
    print()
    print(f'This submission macro-F1 : {result["this_submission_macro_f1"]:.4f}')
    print(f'Best macro-F1 so far     : {result["best_macro_f1"]:.4f}  (at {result["best_at"]})')
    print(f'Attempts remaining       : {result["attempts_remaining"]}')

if __name__ == "__main__":
    print(f"Submitting {PRED_PATH} for {NAME} ({ROLL_NUMBER})...")
    res = submit_predictions(PRED_PATH, NAME, EMAIL, ROLL_NUMBER, COLLEGE_NAME)
    print_results(res)
