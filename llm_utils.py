"""
llm_utils.py
-------------
עטיפה סביב מודל השפה של Google Gemini (ChatGoogleGenerativeAI).

- אם קיים משתנה הסביבה GOOGLE_API_KEY -> נשתמש ב-Gemini האמיתי.
- אם לא -> נחזיר MockChatModel שמדמה תשובות בעברית, כדי שכל הדגמה
  תרוץ גם ללא מפתח וגם במצב לא מקוון (offline).

MockChatModel יורש מ-BaseChatModel של langchain, ולכן הוא משתלב באופן
מלא בתוך שרשראות LCEL, ב-stream(), וב-with_structured_output().
"""

import os
import re
import time
import random
from typing import Any, Iterator, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda

# מודל ברירת המחדל של Gemini
GEMINI_MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# פונקציות עזר ליצירת תשובות מזויפות (Mock)
# ---------------------------------------------------------------------------
def _combined_text(messages: List[BaseMessage]) -> str:
    """מאחד את כל תוכן ההודעות למחרוזת אחת."""
    return "\n".join(str(getattr(m, "content", "")) for m in messages)


def _last_human_text(messages: List[BaseMessage]) -> str:
    """מחזיר את תוכן הודעת המשתמש האחרונה."""
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return str(m.content)
    return str(messages[-1].content) if messages else ""


# מילות מפתch לסיווג פניות (משמש את מודול 5)
_BILLING_WORDS = ["תשלום", "חשבונית", "חיוב", "כסף", "החזר", "מחיר", "כרטיס אשראי", "מנוי"]
_TECH_WORDS = ["שגיאה", "לא עובד", "תקלה", "קורס", "נתקע", "מסך", "סיסמה", "להתחבר",
               "התחברות", "באג", "קרש", "נופל"]


def _classify_mock(text: str) -> str:
    """סיווג מזויף של פניית לקוח לפי מילות מפתח (רק החלק של הפנייה עצמה)."""
    marker = "פנייה של הלקוח"
    idx = text.find(marker)
    body = text[idx:] if idx != -1 else text
    if any(w in body for w in _BILLING_WORDS):
        return "חיוב"
    if any(w in body for w in _TECH_WORDS):
        return "טכני"
    return "כללי"


def _kind_mock(text: str) -> str:
    """סיווג מזויף של נושא כ'יצירתי' או 'עובדתי' (מודול 7)."""
    creative = ["שיר", "סיפור", "בדיחה", "דמיון", "יצירתי", "אגדה", "חרוז"]
    body = text
    if any(w in body for w in creative):
        return "יצירתי"
    return "עובדתי"


_GENERIC_TEMPLATES = [
    "הנה תשובה לדוגמה (מצב Mock) בנושא: «{snippet}». "
    "זהו טקסט מדומה שנוצר ללא קריאה אמיתית ל-Gemini, כדי שההדגמה תרוץ תמיד.",
    "📝 תגובת דמה עבור «{snippet}». "
    "כאשר תגדיר GOOGLE_API_KEY, כאן תופיע תשובה אמיתית מ-Gemini.",
    "במצב הדגמה (ללא מפתח) אני מחזיר תוכן מזויף על «{snippet}» — "
    "השרשרת, ה-state וה-graph עובדים בדיוק כמו במצב האמיתי.",
]


# ---------------------------------------------------------------------------
# מודל מזויף (Mock) שמדמה את ChatGoogleGenerativeAI
# ---------------------------------------------------------------------------
class MockChatModel(BaseChatModel):
    """מודל צ'אט מזויף התואם לממשק של langchain (invoke / stream / structured)."""

    struct_call_count: int = 0  # מונה קריאות ל-with_structured_output (עבור לולאות)

    @property
    def _llm_type(self) -> str:
        return "mock-gemini"

    def _fake_reply(self, messages: List[BaseMessage]) -> str:
        text = _combined_text(messages)
        # זיהוי בקשת סיווג (מודול 5)
        if any(k in text for k in ["סווג", "קטגור", "classify", "תווית"]) and "יצירתי" not in text:
            return _classify_mock(text)
        # זיהוי סיווג יצירתי/עובדתי (מודול 7)
        if "יצירתי" in text and "עובדתי" in text:
            return _kind_mock(_last_human_text(messages))
        snippet = _last_human_text(messages).strip()[:80] or "נושא כללי"
        return random.choice(_GENERIC_TEMPLATES).format(snippet=snippet)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = self._fake_reply(messages)
        message = AIMessage(content=content)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        content = self._fake_reply(messages)
        tokens = re.findall(r"\S+\s*", content) or [content]
        for tok in tokens:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=tok))
            if run_manager:
                run_manager.on_llm_new_token(tok, chunk=chunk)
            time.sleep(0.03)  # השהיה קטנה כדי שהטוקנים "יזרמו" ויראו בבירור
            yield chunk

    def _fake_structured(self, schema: Any) -> Any:
        """יוצר מופע מזויף של סכימת Pydantic (עבור with_structured_output)."""
        self.struct_call_count += 1
        feedbacks = [
            "יש להרחיב את הפתיחה ולהוסיף דוגמה מוחשית.",
            "כדאי לחדד את הטיעון המרכזי ולקצר משפטים ארוכים.",
            "הטיוטה ברורה, קולחת ומספקת — אפשר לאשר.",
        ]
        data = {}
        fields = getattr(schema, "model_fields", {})
        for name, field in fields.items():
            ann = getattr(field, "annotation", str)
            if ann is bool:
                # מאשרים רק בקריאה השלישית -> מדגים לולאה עם כמה סבבים
                data[name] = self.struct_call_count >= 3
            elif ann is int:
                data[name] = self.struct_call_count
            else:
                idx = min(self.struct_call_count - 1, len(feedbacks) - 1)
                data[name] = feedbacks[idx]
        return schema(**data)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        def _call(_input: Any) -> Any:
            return self._fake_structured(schema)

        return RunnableLambda(_call)


# ---------------------------------------------------------------------------
# ממשק ציבורי
# ---------------------------------------------------------------------------
def is_mock_mode() -> bool:
    """האם אנחנו במצב Mock (אין מפתח או שהחבילה אינה מותקנת)?"""
    if not os.getenv("GOOGLE_API_KEY"):
        return True
    try:
        import langchain_google_genai  # noqa: F401
        return False
    except Exception:
        return True


def get_llm(temperature: float = 0.7, model: str = GEMINI_MODEL):
    """מחזיר מודל שפה: Gemini אמיתי אם יש מפתח, אחרת MockChatModel."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return MockChatModel()
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )
    except Exception:
        # אם החבילה חסרה או נכשלה האתחול — נופלים בחזרה ל-Mock
        return MockChatModel()
