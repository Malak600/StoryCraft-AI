"""Generates several Arabic stories with the REAL story service and shows, for each, whether it passed the quality gate
or was replaced by a verified story, and why. Your keys are typed here, used only for these requests, and never saved.
Run it with SELFTEST_ARABIC.bat."""
import getpass, os, sys, time
import generate_api as g
import story_quality as sq

IDEAS = ["ولد صغير يلعب مع قطة", "ثعلب يشعر بالملل في الغابة", "سلحفاة تحلم بالوصول إلى قمة الجبل", "طفلة تخاف من الظلام",
         "صديقان يتخاصمان على كرة", "عصفورة ضائعة في المدرسة", "نملة تحتاج إلى مساعدة أصدقائها", "فتاة تزرع بذرة في حديقة جدتها"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else len(IDEAS)

acct = os.environ.get("CF_ACCOUNT_ID") or input("Cloudflare Account ID (32 letters and numbers): ").strip()
tok = os.environ.get("CF_API_TOKEN") or getpass.getpass("Cloudflare API token (hidden while you type): ").strip()
passed = replaced = 0
for i, idea in enumerate(IDEAS[:N], 1):
    t0 = time.time()
    print(f"\n[{i}/{N}] {idea}")
    try:
        r = g.generate(g.GenerateRequest(idea=idea, max_words=None, language="ar", tone="warm"), acct, tok)
    except Exception as e:
        print("   ERROR:", getattr(e, "detail", e)); continue
    q = r["quality"]
    again = sq.validate_text(r["story"], "ar")                  # check the shown text once more, independently
    flag = "PASSED the gate" if q["source"] == "generated" else "REPLACED by verified story '" + str(q.get("bank_id")) + "'"
    passed += q["source"] == "generated"; replaced += q["source"] != "generated"
    print(f"   {flag} | attempts {q['attempts']} | {time.time() - t0:.0f}s | shown text valid: {again['ok']}")
    for c in q["checks"]:
        if not c["ok"]:
            print("     failed check:", c["name"], "-", c["detail"])
    for why in q.get("reasons", [])[:3]:
        print("     reason:", why)
    print("   ", r["title"], "|", r["story"][:110].replace("\n", " "), "...")
print(f"\nSummary: {passed} generated stories passed, {replaced} were replaced by verified stories, out of {N}.")
print("A story you SEE has always passed the gate: either it is the generated one, or a verified one.")
