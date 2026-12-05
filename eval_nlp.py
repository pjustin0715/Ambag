"""Compact, reproducible 50-sample evaluation of bot_nlp.py for the NLP final paper."""
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bot_nlp
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

TASKS = [
    ("T1", "Prepare presentation slides"),
    ("T2", "Write literature review"),
    ("T3", "Design database schema"),
    ("T4", "Implement login module"),
    ("T5", "Test API endpoints"),
    ("T6", "Submit final paper"),
    ("T7", "Create user manual"),
    ("T8", "Record demo video"),
    ("T9", "Review pull requests"),
    ("T10", "Deploy to server"),
]
OPEN_TITLES = [title for _, title in TASKS]
CANDIDATES = [
    {"id": tid, "properties": {"Task Name": {"title": [{"text": {"content": title}}]}}}
    for tid, title in TASKS
]

# 50 synthetic Teams-style messages: 35 task-related (32 single-task + 3 ambiguous) + 15 casual chatter
# Format: (id, message, task_phrase_or_None, gold_id_or_none, category)
SAMPLES = [
    # Clean English (8)
    (1, "Mark prepare presentation slides as done", "prepare presentation slides", "T1", "clean"),
    (2, "I finished writing the literature review", "writing the literature review", "T2", "clean"),
    (3, "We need to design database schema by Friday", "design database schema", "T3", "clean"),
    (4, "The login module is now implemented", "login module", "T4", "clean"),
    (5, "Can you test API endpoints tomorrow?", "test API endpoints", "T5", "clean"),
    (6, "Submit final paper is due on Monday", "submit final paper", "T6", "clean"),
    (7, "I will create user manual this week", "create user manual", "T7", "clean"),
    (8, "Deploy to server is scheduled for Thursday", "deploy to server", "T10", "clean"),

    # Taglish / Code-switched (10)
    (9, "Tapos na yung presentation slides ko", "yung presentation slides ko", "T1", "taglish"),
    (10, "Ako na bahala sa literature review bukas", "literature review", "T2", "taglish"),
    (11, "Pa-extend naman ng deadline sa database schema", "database schema", "T3", "taglish"),
    (12, "Si Jonas na sa login module sa Thursday", "login module", "T4", "taglish"),
    (13, "Na-test ko na yung API endpoints, ok naman", "Na-test ko na yung API endpoints", "T5", "taglish"),
    (14, "Hindi ko pa nasusubmit ang final paper", "ang final paper", "T6", "taglish"),
    (15, "Gagawa pa ako ng user manual mamaya", "user manual", "T7", "taglish"),
    (16, "Kailan ba ang record ng demo video natin?", "record ng demo video", "T8", "taglish"),
    (17, "Ni-review ko na yung mga pull requests", "ni-review na pull requests", "T9", "taglish"),
    (18, "Ide-deploy ko na sa server mamayang gabi", "ide-deploy sa server", "T10", "taglish"),

    # Typos (6)
    (19, "databse schema finished na", "databse schema", "T3", "typo"),
    (20, "finsihed the litreature review", "litreature review", "T2", "typo"),
    (21, "tset api endpoints today", "tset api endpoints", "T5", "typo"),
    (22, "subimt final paper now", "subimt final paper", "T6", "typo"),
    (23, "recrod demo video tonight", "recrod demo video", "T8", "typo"),
    (24, "deploy to servr done", "deploy to servr", "T10", "typo"),

    # Slang & Abbreviations (5)
    (25, "lit rev done na lods", "lit rev", "T2", "slang"),
    (26, "pr reviews done na", "pr reviews", "T9", "slang"),
    (27, "ppt ok na, pa-check na lang", "ppt", "T1", "slang"),
    (28, "demo vid recorded na po", "demo vid recorded", "T8", "slang"),
    (29, "manual ready na, pa-check", "manual", "T7", "slang"),

    # Negation / Hold (3)
    (30, "Don't mark the login module as done yet", "the login module", "T4", "negation"),
    (31, "Wag muna i-deploy sa server", "i-deploy sa server", "T10", "negation"),
    (32, "Wala pang nag-review ng pull requests", "nag-review ng pull requests", "T9", "negation"),

    # Ambiguous (3, gold: none)
    (33, "Mark the review as done", "the review", "none", "ambiguous"),
    (34, "Finish the report by tomorrow", "the report", "none", "ambiguous"),
    (35, "Prepare the slides and demo video", "the slides and demo video", "none", "ambiguous"),

    # Casual Chatter / Non-Task (15, gold: none)
    (36, "haha oo nga eh", None, "none", "chatter"),
    (37, "kain muna tayo", None, "none", "chatter"),
    (38, "sige g", None, "none", "chatter"),
    (39, "gutom na ako", None, "none", "chatter"),
    (40, "Good morning everyone!", None, "none", "chatter"),
    (41, "Thanks for the help po!", None, "none", "chatter"),
    (42, "Lunch tayo mamaya?", None, "none", "chatter"),
    (43, "Sino may charger?", None, "none", "chatter"),
    (44, "grabe ang traffic kanina", None, "none", "chatter"),
    (45, "wait lang, ang lag ng wifi", None, "none", "chatter"),
    (46, "Will it rain tomorrow?", None, "none", "chatter"),
    (47, "Can we move the meeting to 3pm?", None, "none", "chatter"),
    (48, "Please send the Zoom link", None, "none", "chatter"),
    (49, "pwede ba mag-call mamaya?", None, "none", "chatter"),
    (50, "ingat sa pag-uwi guys!", None, "none", "chatter"),
]

assert len(SAMPLES) == 50


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, (center - half) * 100), min(100.0, (center + half) * 100))


def main():
    # 1. Pre-filter evaluation on all 50 messages
    tp = fp = tn = fn = 0
    pf_fp_list, pf_fn_list = [], []
    for sid, msg, phrase, gold, cat in SAMPLES:
        is_task = cat != "chatter"
        pred = bot_nlp.looks_like_task(msg, open_titles=OPEN_TITLES)
        if is_task and pred:
            tp += 1
        elif is_task and not pred:
            fn += 1
            pf_fn_list.append((sid, msg))
        elif not is_task and pred:
            fp += 1
            pf_fp_list.append((sid, msg))
        else:
            tn += 1

    pf_rec = tp / (tp + fn)
    pf_prec = tp / (tp + fp)
    pf_spec = tn / (tn + fp)
    pf_f1 = 2 * pf_prec * pf_rec / (pf_prec + pf_rec)

    print(f"PRE-FILTER (n=50): TP={tp} FN={fn} TN={tn} FP={fp}")
    print(
        f"  Recall={pf_rec*100:.1f}% CI={wilson_ci(tp, tp+fn)} | "
        f"Precision={pf_prec*100:.1f}% | "
        f"Specificity={pf_spec*100:.1f}% CI={wilson_ci(tn, tn+fp)} | F1={pf_f1*100:.1f}%"
    )
    print("  False negatives:", pf_fn_list)
    print("  False positives:", pf_fp_list)

    # 2. Matcher evaluation on the 35 task-related messages (task-phrase condition)
    task_samples = [s for s in SAMPLES if s[4] != "chatter"]

    def baseline_exact(phrase: str) -> str:
        low = phrase.lower().strip()
        for tid, title in TASKS:
            if title.lower() in low:
                return tid
        return "none"

    def baseline_raw_overlap(phrase: str, thresh: float = 0.40) -> str:
        pw = set(phrase.lower().split())
        best_id, best_s = "none", 0.0
        for tid, title in TASKS:
            tw = set(title.lower().split())
            s = len(pw & tw) / len(tw)
            if s > best_s:
                best_s, best_id = s, tid
        return best_id if best_s >= thresh else "none"

    def ambag_match(phrase: str, thresh: float = 0.75) -> tuple[str, float]:
        best_id, best_s = None, 0.0
        for tid, title in TASKS:
            s = bot_nlp.task_similarity(phrase, title)
            if s > best_s:
                best_s, best_id = s, tid
        return (best_id if best_s >= thresh else "none"), round(best_s, 2)

    def eval_matcher(fn_pred):
        correct = wrong_task = top1_ok = 0
        per_cat = {}
        details = []
        for sid, msg, phrase, gold, cat in task_samples:
            out = fn_pred(phrase)
            pred, score = out if isinstance(out, tuple) else (out, None)
            ok = pred == gold
            if ok:
                correct += 1
            if gold != "none" and ok:
                top1_ok += 1
            if pred != "none" and pred != gold:
                wrong_task += 1
            per_cat.setdefault(cat, [0, 0])
            per_cat[cat][1] += 1
            if ok:
                per_cat[cat][0] += 1
            details.append((sid, msg, phrase, gold, pred, score, cat, ok))
        return correct, top1_ok, wrong_task, per_cat, details

    # Stratified 70/30 split of 35 task samples (24 dev / 11 test)
    rng = random.Random(42)
    by_cat = {}
    for s in task_samples:
        by_cat.setdefault(s[4], []).append(s)
    dev_set, test_set = [], []
    for cat, items in by_cat.items():
        items = list(items)
        rng.shuffle(items)
        n_test = max(1, round(len(items) * 0.30))
        test_set.extend(items[:n_test])
        dev_set.extend(items[n_test:])

    print(f"\nStratified split: dev={len(dev_set)}, test={len(test_set)}")
    for name, fn in [
        ("B1 Exact", baseline_exact),
        ("B2 Raw Overlap (0.40)", lambda p: baseline_raw_overlap(p, 0.40)),
        ("Ambag (0.60)", lambda p: ambag_match(p, 0.60)),
        ("Ambag (0.75 default)", lambda p: ambag_match(p, 0.75)),
        ("Ambag (0.85)", lambda p: ambag_match(p, 0.85)),
        ("Ambag (0.90)", lambda p: ambag_match(p, 0.90)),
    ]:
        c, t1, wt, pc, det = eval_matcher(fn)
        ci = wilson_ci(c, len(task_samples))
        tc = sum(
            1
            for s in test_set
            if (fn(s[2])[0] if isinstance(fn(s[2]), tuple) else fn(s[2])) == s[3]
        )
        print(
            f"  {name:24s} | Acc={c}/{len(task_samples)} ({c/len(task_samples)*100:.1f}%, CI [{ci[0]:.1f}, {ci[1]:.1f}]) | "
            f"Top1={t1}/32 ({t1/32*100:.1f}%) | Wrong={wt}/{len(task_samples)} ({wt/len(task_samples)*100:.1f}%) | "
            f"Test={tc}/{len(test_set)} ({tc/len(test_set)*100:.1f}%)"
        )
        if name == "Ambag (0.75 default)":
            print("    Per-category:", {k: f"{v[0]}/{v[1]} ({v[0]/v[1]*100:.0f}%)" for k, v in pc.items()})
            print("    Errors:")
            for d in det:
                if not d[7]:
                    print("     ", d)

    # 3. Porter Stemmer vs WordNet Lemmatizer comparison
    ps = PorterStemmer()
    words_cmp = [
        "slides", "responses", "requests", "implemented", "writing",
        "wrote", "deployed", "reviewing", "presentation", "nasubmit",
    ]
    print("\nSTEM vs LEMMA:")
    for w in words_cmp:
        st = ps.stem(w)
        lm = bot_nlp._lemmatizer.lemmatize(bot_nlp._lemmatizer.lemmatize(w, "v"), "n")
        print(f"  {w:14s} | stem={st:14s} | lemma={lm}")

    # 4. Token counts & stopword reduction across 50 messages
    ws_toks = [w for _, m, _, _, _ in SAMPLES for w in m.split()]
    rx_toks = []
    norm_toks_all = []
    for _, m, _, _, _ in SAMPLES:
        cleaned = re.sub(r"\b(?:mag|nag|pag|ni|na|in|ipa)-([a-z0-9]+)\b", r"\1", m.lower())
        rx_toks.extend(re.findall(r"[a-z0-9]+", cleaned))
        norm_toks_all.extend(sorted(bot_nlp.normalize_tokens(m)))
    print(
        f"\nCORPUS STATS: msgs=50, ws_tokens={len(ws_toks)} ({len(set(ws_toks))} unique), "
        f"regex_tokens={len(rx_toks)} ({len(set(rx_toks))} unique), "
        f"after_norm_tokens={len(norm_toks_all)} ({len(set(norm_toks_all))} unique)"
    )
    print(f"  EN stopwords={len(stopwords.words('english'))}, TL stopwords={len(bot_nlp._TAGALOG_STOP_WORDS)}")

    # 5. Before/After normalization examples (12 examples)
    print("\nBEFORE / AFTER (12 examples):")
    for idx in [1, 2, 9, 11, 13, 14, 17, 18, 19, 25, 30, 31]:
        _, msg, _, _, _ = SAMPLES[idx - 1]
        print(f"  #{idx:2d} {msg!r} -> {sorted(bot_nlp.normalize_tokens(msg))}")

    # 6. Clean Teams HTML examples (5 examples)
    print("\nCLEAN TEAMS EXAMPLES:")
    html_cases = [
        ('<p>ako na bahala sa login module</p>', None),
        ('<blockquote itemid="m1"><p>Prepare presentation slides</p></blockquote><p>ako na pala dito</p>', {"m1": ["Prepare presentation slides"]}),
        ('<p>tapos na &amp; ok na</p><img src="https://x/emoticon/smile.png">', None),
        ('<p>🔔 quick heads up, slides is due tomorrow</p>', None),
        ('<p>heads up, Jonas will submit the final paper tomorrow</p>', None),
    ]
    for raw, mt in html_cases:
        cleaned = bot_nlp.clean_teams_text(raw, msg_tasks=mt)
        body = bot_nlp._strip_tags(re.sub(r"<blockquote[^>]*>.*?</blockquote>", "", raw, flags=re.I | re.S))
        dropped = body.startswith(bot_nlp.BOT_PREFIX) or any(sig in body for sig in bot_nlp._BOT_SIGNATURES)
        print(f"  {raw!r} -> dropped={dropped}, text={cleaned!r}")


if __name__ == "__main__":
    main()
