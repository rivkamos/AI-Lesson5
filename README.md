# 🎓 קורס אינטראקטיבי: LangChain / LangGraph עם Gemini

אפליקציית הוראה ב-**Streamlit** להדגמה שלב-אחר-שלב של מושגי הליבה ב-LangChain
ו-LangGraph. כל מודול מדגים **דפוס שימוש שונה** ב-Google Gemini, וכל דגמה רצה
**רק בלחיצת כפתור** — כך אפשר ללמד מושג אחד בכל פעם.

## 📚 המודולים

| # | נושא | דפוס Gemini |
|---|------|-------------|
| 1 | LCEL & Chains | `invoke()` בסיסי — `prompt \| model \| parser` |
| 2 | Chains & Expressions | קריאות מקבילות (`RunnableParallel` / `RunnablePassthrough`) |
| 3 | LangGraph: Nodes & Edges | **streaming** (`stream()`) + ציור הגרף ב-Mermaid |
| 4 | State Management | reducer (`operator.add`) שמצבר היסטוריית הודעות |
| 5 | Branching | Gemini כמסווג + `add_conditional_edges` |
| 6 | Loops | **structured output** (JSON) שמחליט אם להמשיך בלולאה |
| 7 | Custom Flows | system prompt + `temperature` + ענף + לולאה, עם `st.status` |

## 🛠️ התקנה

```bash
# מומלץ ליצור סביבה וירטואלית
python -m venv .venv
.venv\Scripts\activate        # ב-Windows (PowerShell)
# source .venv/bin/activate   # ב-macOS / Linux

pip install -r requirements.txt
```

## 🔑 הגדרת GOOGLE_API_KEY

יש להשיג מפתח מ-[Google AI Studio](https://aistudio.google.com/app/apikey).

**Windows — PowerShell:**
```powershell
$env:GOOGLE_API_KEY = "המפתח-שלך-כאן"
```

**Windows — CMD:**
```cmd
set GOOGLE_API_KEY=המפתח-שלך-כאן
```

**macOS / Linux:**
```bash
export GOOGLE_API_KEY="המפתח-שלך-כאן"
```

> 💡 **מצב Mock:** אם לא הוגדר `GOOGLE_API_KEY` (או שהחבילה חסרה), האפליקציה
> עוברת אוטומטית ל-**מצב הדגמה** ומחזירה תשובות מדומות בעברית. כל המודולים,
> ה-state וה-graphs עובדים בדיוק כרגיל — כך אפשר ללמד גם ללא מפתח וגם offline.

## ▶️ הרצה

```bash
streamlit run app.py
```

האפליקציה תיפתח בדפדפן. בחרו מודול מהתפריט הצדדי ולחצו על "▶️ הרץ דוגמה".

## 🗂️ מבנה הפרויקט

```
demos/
├── app.py            # האפליקציה — 7 המודולים והניווט
├── llm_utils.py      # get_llm() + MockChatModel (עטיפת Gemini / מצב Mock)
├── requirements.txt
└── README.md
```

## ✨ עקרונות עיצוב

- **הקוד המוצג = הקוד שרץ.** כל מודול מציג את קוד המקור האמיתי דרך
  `inspect.getsource()`, כך שאין פער בין ההסבר לבין מה שבאמת מתבצע.
- **הפיכת הבלתי-נראה לנראה.** מודולים 4 ו-6 מציגים את ה-`state` המלא אחרי כל
  צומת; מודול 3 מזרים טוקנים בזמן אמת; מודול 7 מציג התקדמות צומת-אחר-צומת.
- **כל הסברים בעברית**, כל הקוד באנגלית.
- **הדגמה בלחיצה בלבד** — שום דבר לא רץ בטעינת העמוד.

## 📝 הערה על ציור הגרפים (Mermaid)

ציור הדיאגרמות משתמש ב-`mermaid.js` מ-CDN, ולכן דורש חיבור לאינטרנט.
מתחת לכל דיאגרמה מוצג גם קוד ה-Mermaid הגולמי (במודול 3), כך שאפשר ללמד
את מבנה הגרף גם ללא רינדור.
