"""
app.py
-------
אפליקציית הוראה אינטראקטיבית ב-Streamlit להדגמת מושגים ב-LangChain / LangGraph.

10 מודולים, כל אחד מדגים דפוס שימוש שונה ב-Gemini:
  1. LCEL & Chains            -> invoke() בסיסי
  2. Chains & Expressions     -> קריאות מקבילות (RunnableParallel)
  3. LangGraph: Nodes & Edges -> streaming (stream())
  4. State Management         -> reducer שמצבר היסטוריית הודעות
  5. Branching                -> Gemini כמסווג + conditional edges
  6. Loops                    -> structured output (JSON) שמחליט אם להמשיך
  7. Custom Flows             -> system prompt + temperature + ענף + לולאה
  8. RunnableBranch & Composability -> ניתוב ב-LCEL + הרכבת שרשראות
  9. Dynamic routing (live)   -> בחירת צומת אחד מתוך 3 בזמן אמת (stream updates)
 10. Subgraph / nested graph  -> צומת שקורא לצומת אחר (subgraph.invoke)

כל הטקסטים בעברית. הקוד באנגלית. כל דגמה רצה רק בלחיצת כפתור ייעודי.
"""

import inspect
import operator
from typing import Annotated, List

import streamlit as st
import streamlit.components.v1 as components
from typing_extensions import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch,
    RunnableLambda,
)
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from llm_utils import get_llm, is_mock_mode


# ===========================================================================
# הגדרות עמוד + עיצוב
# ===========================================================================
st.set_page_config(page_title="קורס LangChain / LangGraph", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
    .main .block-container { direction: rtl; text-align: right; }
    section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
    .stCodeBlock, code, pre { direction: ltr; text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_code(func) -> None:
    """מציג את קוד המקור המדויק של הפונקציה שרצה (inspect.getsource)."""
    with st.expander("🔍 הצג קוד — זהו הקוד המדויק שרץ"):
        st.code(inspect.getsource(func), language="python")


def render_mermaid(mermaid_code: str, height: int = 260) -> None:
    """מצייר דיאגרמת mermaid של הגרף (דורש חיבור לאינטרנט לטעינת mermaid.js)."""
    html = f"""
    <div class="mermaid" style="direction:ltr;text-align:left;">{mermaid_code}</div>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    <script>mermaid.initialize({{startOnLoad:true}});</script>
    """
    components.html(html, height=height)


def module_header(title: str, description: str) -> None:
    st.header(title)
    st.info(description)


# ===========================================================================
# מודול 1 — LCEL & Chains  (invoke בסיסי)
# ===========================================================================
def demo_m1(topic: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        "כתוב פסקה קצרה, ברורה ומעניינת בעברית על הנושא: {topic}"
    )
    llm = get_llm()
    chain = prompt | llm | StrOutputParser()   # <-- זו ה-LCEL: prompt | model | parser
    return chain.invoke({"topic": topic})


def module_1() -> None:
    module_header(
        "מודול 1 — LCEL & Chains",
        "LCEL (LangChain Expression Language) מאפשר לחבר רכיבים עם האופרטור |. "
        "כאן נבנה שרשרת בסיסית: prompt | model | parser, ונריץ אותה בקריאת invoke() "
        "יחידה. זהו אבן הבניין הבסיסית של כל דבר ב-LangChain.",
    )
    topic = st.text_input("הכנס נושא:", value="שעון", key="m1_topic")
    if st.button("▶️ הרץ דוגמה", key="m1_btn"):
        with st.spinner("מריץ שרשרת..."):
            st.session_state.m1_result = demo_m1(topic)

    if "m1_result" in st.session_state:
        st.subheader("📤 תוצאה")
        st.write(st.session_state.m1_result)

    show_code(demo_m1)


# ===========================================================================
# מודול 2 — Chains & Expressions  (RunnableParallel / RunnablePassthrough)
# ===========================================================================
def demo_m2(topic: str) -> dict:
    llm = get_llm()
    pros = ChatPromptTemplate.from_template("מנה 3 יתרונות בקצרה בעברית על: {topic}") | llm | StrOutputParser()
    cons = ChatPromptTemplate.from_template("מנה 3 חסרונות בקצרה בעברית על: {topic}") | llm | StrOutputParser()
    summary = ChatPromptTemplate.from_template("סכם במשפט אחד בעברית את: {topic}") | llm | StrOutputParser()

    # קלט אחד מתפצל לשלוש קריאות מקבילות, והתוצאות ממוזגות למילון אחד
    parallel = RunnableParallel(
        topic=RunnablePassthrough() | (lambda d: d["topic"]),
        pros=pros,
        cons=cons,
        summary=summary,
    )
    return parallel.invoke({"topic": topic})


def module_2() -> None:
    module_header(
        "מודול 2 — Chains & Expressions (הרכבה מקבילה)",
        "RunnableParallel מריץ כמה שרשראות במקביל על אותו קלט וממזג את התוצאות למילון. "
        "RunnablePassthrough מעביר את הקלט כמו שהוא. כך אפשר לפַצֵּל קלט אחד "
        "למספר משימות (יתרונות, חסרונות, סיכום) בו-זמנית.",
    )
    topic = st.text_input("הכנס נושא:", value="עבודה מהבית", key="m2_topic")
    if st.button("▶️ הרץ דוגמה", key="m2_btn"):
        with st.spinner("מריץ קריאות מקבילות..."):
            st.session_state.m2_result = demo_m2(topic)

    if "m2_result" in st.session_state:
        res = st.session_state.m2_result
        st.subheader("📤 תוצאות (מוזגו ממספר קריאות מקבילות)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ✅ יתרונות")
            st.write(res["pros"])
        with c2:
            st.markdown("#### ❌ חסרונות")
            st.write(res["cons"])
        st.markdown("#### 📌 סיכום")
        st.write(res["summary"])

    show_code(demo_m2)


# ===========================================================================
# מודול 3 — LangGraph: Nodes & Edges  (streaming)
# ===========================================================================
def build_m3_graph(on_token=None):
    llm = get_llm()

    class State(TypedDict):
        topic: str
        result: str

    def generate(state: State):
        text = ""
        # stream() מחזיר את התשובה טוקן-אחר-טוקן במקום בבת אחת
        for chunk in llm.stream(f"כתוב שיר קצר ומחורז בעברית על: {state['topic']}"):
            text += chunk.content
            if on_token:
                on_token(text)
        return {"result": text}

    graph = StateGraph(State)
    graph.add_node("generate", generate)   # 🟢 צומת
    graph.add_edge(START, "generate")      # ➡️ קשת
    graph.add_edge("generate", END)
    return graph.compile()


def module_3() -> None:
    module_header(
        "מודול 3 — LangGraph: Nodes & Edges",
        "LangGraph מייצג זרימה כגרף של צמתים (Nodes) וקשתות (Edges). כאן נבנה StateGraph "
        "מינימלי עם צומת יחיד. הדפוס של Gemini: streaming — הטוקנים מגיעים אחד-אחד "
        "ואפשר לראות את התשובה נכתבת בזמן אמת.",
    )
    topic = st.text_input("הכנס נושא לשיר:", value="הים בקיץ", key="m3_topic")
    if st.button("▶️ הרץ דוגמה (עם streaming)", key="m3_btn"):
        st.subheader("📤 זרימת טוקנים בזמן אמת")
        placeholder = st.empty()
        graph = build_m3_graph(on_token=lambda t: placeholder.markdown(t))
        result = graph.invoke({"topic": topic})
        st.session_state.m3_result = result["result"]
        st.session_state.m3_mermaid = graph.get_graph().draw_mermaid()

    if "m3_result" in st.session_state:
        st.subheader("📤 תוצאה סופית")
        st.write(st.session_state.m3_result)
        st.subheader("🗺️ מבנה הגרף")
        render_mermaid(st.session_state.m3_mermaid)
        with st.expander("📄 קוד ה-Mermaid של הגרף"):
            st.code(st.session_state.m3_mermaid, language="text")

    show_code(build_m3_graph)


# ===========================================================================
# מודול 4 — State Management & Shared Context  (reducer)
# ===========================================================================
def build_m4_graph(questions: List[str]):
    llm = get_llm()

    class State(TypedDict):
        # ה-reducer operator.add מצבר רשימות במקום לדרוס אותן
        messages: Annotated[list, operator.add]

    def make_turn(question: str):
        def turn(state: State):
            history = state["messages"]
            response = llm.invoke(history + [HumanMessage(question)])
            # מחזירים רק את התוספת — ה-reducer יחבר אותה למצב הקיים
            return {"messages": [HumanMessage(question), AIMessage(response.content)]}
        return turn

    graph = StateGraph(State)
    prev = START
    for i, q in enumerate(questions):
        name = f"turn_{i + 1}"
        graph.add_node(name, make_turn(q))
        graph.add_edge(prev, name)
        prev = name
    graph.add_edge(prev, END)
    return graph.compile()


def module_4() -> None:
    module_header(
        "מודול 4 — State Management & Shared Context",
        "כאשר מגדירים שדה עם reducer (למשל operator.add על רשימה), כל צומת מחזיר רק "
        "את התוספת שלו — וה-reducer מצבר אותה למצב המשותף. כך היסטוריית השיחה גדלה "
        "בהדרגה ונשמרת בין הצמתים (multi-turn).",
    )
    st.markdown("**שלוש שאלות עוקבות (המשך שיחה):**")
    q1 = st.text_input("שאלה 1", value="מהי בירת צרפת?", key="m4_q1")
    q2 = st.text_input("שאלה 2", value="וכמה תושבים גרים בה?", key="m4_q2")
    q3 = st.text_input("שאלה 3", value="ומהו המאכל המפורסם שלה?", key="m4_q3")

    if st.button("▶️ הרץ דוגמה", key="m4_btn"):
        with st.spinner("מריץ שיחה רב-תורית..."):
            graph = build_m4_graph([q1, q2, q3])
            states = list(graph.stream({"messages": []}, stream_mode="values"))
            st.session_state.m4_states = states
            st.session_state.m4_mermaid = graph.get_graph().draw_mermaid()

    if "m4_states" in st.session_state:
        st.subheader("📊 המצב (state) אחרי כל צומת")
        for i, snap in enumerate(st.session_state.m4_states):
            rows = []
            for msg in snap["messages"]:
                role = "👤 משתמש" if isinstance(msg, HumanMessage) else "🤖 מודל"
                rows.append({"תפקיד": role, "תוכן": str(msg.content)[:120]})
            label = "מצב התחלתי (ריק)" if i == 0 else f"אחרי צומת turn_{i}"
            st.markdown(f"**שלב {i} — {label}** · מספר הודעות: {len(snap['messages'])}")
            if rows:
                st.table(rows)
            else:
                st.caption("— אין הודעות עדיין —")
        st.subheader("🗺️ מבנה הגרף")
        render_mermaid(st.session_state.m4_mermaid)

    show_code(build_m4_graph)


# ===========================================================================
# מודול 5 — Branching  (conditional edges + Gemini כמסווג)
# ===========================================================================
def build_m5_graph():
    llm = get_llm()

    class State(TypedDict):
        text: str
        category: str
        answer: str

    def classify(state: State):
        prompt = ChatPromptTemplate.from_template(
            "אתה מסווג פניות לשירות לקוחות. סווג לאחת הקטגוריות בלבד: "
            "'טכני', 'חיוב', 'כללי'. החזר אך ורק את שם הקטגוריה, ללא הסבר.\n\n"
            "פנייה של הלקוח:\n{text}"
        )
        label = (prompt | llm | StrOutputParser()).invoke({"text": state["text"]}).strip()
        category = "כללי"
        for c in ["טכני", "חיוב", "כללי"]:
            if c in label:
                category = c
                break
        return {"category": category}

    def tech(state: State):
        return {"answer": llm.invoke(f"ענה בקצרה ללקוח על תקלה טכנית: {state['text']}").content}

    def billing(state: State):
        return {"answer": llm.invoke(f"ענה בקצרה ללקוח בנושא חיוב/תשלום: {state['text']}").content}

    def general(state: State):
        return {"answer": llm.invoke(f"ענה בקצרה ללקוח על פנייה כללית: {state['text']}").content}

    def route(state: State) -> str:
        return state["category"]   # ערך ההחזרה קובע לאיזה צומת נמשיך

    graph = StateGraph(State)
    graph.add_node("classify", classify)
    graph.add_node("tech", tech)
    graph.add_node("billing", billing)
    graph.add_node("general", general)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify", route,
        {"טכני": "tech", "חיוב": "billing", "כללי": "general"},
    )
    for n in ["tech", "billing", "general"]:
        graph.add_edge(n, END)
    return graph.compile()


def module_5() -> None:
    module_header(
        "מודול 5 — Branching (קשתות מותנות)",
        "add_conditional_edges מאפשר להסתעף לצמתים שונים לפי פונקציית router. "
        "הדפוס של Gemini: להשתמש בו כמסווג — מבקשים ממנו תווית (טכני/חיוב/כללי), "
        "ולפי התווית מנתבים את הזרימה לצומת המתאים.",
    )
    examples = {
        "תקלה טכנית": "האפליקציה קורסת בכל פעם שאני מנסה להתחבר, מופיעה שגיאה במסך.",
        "חיוב": "חויבתי פעמיים על המנוי החודשי, אני רוצה החזר כספי.",
        "כללי": "מתי שעות הפעילות של המשרדים שלכם?",
    }
    choice = st.selectbox("בחר פנייה לדוגמה:", list(examples.keys()), key="m5_choice")
    text = st.text_area("או ערוך את הפנייה:", value=examples[choice], key="m5_text")

    if st.button("▶️ הרץ דוגמה", key="m5_btn"):
        with st.spinner("מסווג ומנתב..."):
            graph = build_m5_graph()
            st.session_state.m5_result = graph.invoke({"text": text})
            st.session_state.m5_mermaid = graph.get_graph().draw_mermaid()

    if "m5_result" in st.session_state:
        res = st.session_state.m5_result
        st.subheader("📤 תוצאה")
        st.success(f"🧭 הענף שנבחר: **{res['category']}**")
        st.write(res["answer"])
        st.subheader("🗺️ מבנה הגרף")
        render_mermaid(st.session_state.m5_mermaid, height=320)

    show_code(build_m5_graph)


# ===========================================================================
# מודול 6 — Loops  (מחזור עם structured output)
# ===========================================================================
def build_m6_graph(max_iter: int = 4):
    llm = get_llm()

    class Critique(BaseModel):
        good_enough: bool = Field(description="האם הטיוטה מספיק טובה")
        feedback: str = Field(description="משוב קצר לשיפור")

    class State(TypedDict):
        topic: str
        draft: str
        feedback: str
        good_enough: bool
        iterations: int
        history: Annotated[list, operator.add]

    def draft_node(state: State):
        text = llm.invoke(f"כתוב טיוטה קצרה בעברית על: {state['topic']}").content
        return {"draft": text, "iterations": 0, "good_enough": False,
                "history": [f"✍️ טיוטה ראשונית: {text[:70]}..."]}

    def critique_node(state: State):
        # structured output: Gemini מחזיר JSON תקין לפי הסכימה Critique
        critic = llm.with_structured_output(Critique)
        res = critic.invoke(
            "בקר את הטיוטה הבאה. החזר good_enough (bool) ו-feedback (str).\n\n"
            f"טיוטה:\n{state['draft']}"
        )
        return {"good_enough": res.good_enough, "feedback": res.feedback,
                "history": [f"🔎 ביקורת (סבב {state['iterations']}): "
                            f"good_enough={res.good_enough} | {res.feedback[:60]}"]}

    def revise_node(state: State):
        text = llm.invoke(
            f"שפר את הטיוטה לפי המשוב.\nטיוטה: {state['draft']}\nמשוב: {state['feedback']}"
        ).content
        return {"draft": text, "iterations": state["iterations"] + 1,
                "history": [f"🔧 תיקון (סבב {state['iterations'] + 1}): {text[:70]}..."]}

    def should_continue(state: State) -> str:
        # תנאי יציאה: או שהטיוטה מספיק טובה, או שהגענו למקסימום סבבים
        if state["good_enough"] or state["iterations"] >= max_iter:
            return "end"
        return "revise"

    graph = StateGraph(State)
    graph.add_node("draft", draft_node)
    graph.add_node("critique", critique_node)
    graph.add_node("revise", revise_node)
    graph.add_edge(START, "draft")
    graph.add_edge("draft", "critique")
    graph.add_conditional_edges("critique", should_continue,
                                {"revise": "revise", "end": END})
    graph.add_edge("revise", "critique")   # 🔁 הקשת שסוגרת את הלולאה
    return graph.compile()


def module_6() -> None:
    module_header(
        "מודול 6 — Loops (מחזורים)",
        "גרף יכול להכיל מחזור: draft → critique → revise → critique ... עד שמתקיים תנאי. "
        "הדפוס של Gemini: structured output — מבקשים ממנו להחזיר JSON "
        "({good_enough, feedback}), ולפי התוצאה מחליטים אם להמשיך בלולאה או לצאת.",
    )
    topic = st.text_input("הכנס נושא לטיוטה:", value="החשיבות של שינה טובה", key="m6_topic")
    max_iter = st.slider("מקסימום סבבי תיקון:", 1, 6, 4, key="m6_max")

    if st.button("▶️ הרץ דוגמה", key="m6_btn"):
        with st.spinner("כותב, מבקר ומתקן בלולאה..."):
            graph = build_m6_graph(max_iter=max_iter)
            states = list(graph.stream({"topic": topic}, stream_mode="values"))
            st.session_state.m6_states = states
            st.session_state.m6_mermaid = graph.get_graph().draw_mermaid()

    if "m6_states" in st.session_state:
        states = st.session_state.m6_states
        final = states[-1]
        st.subheader("📤 תוצאה סופית")
        st.metric("מספר סבבי תיקון", final.get("iterations", 0))
        st.write(final.get("draft", ""))

        st.subheader("🧾 יומן הלולאה (state בכל מעבר)")
        history = final.get("history", [])
        st.table([{"שלב": i + 1, "פעולה": h} for i, h in enumerate(history)])

        st.subheader("🗺️ מבנה הגרף")
        render_mermaid(st.session_state.m6_mermaid, height=340)

    show_code(build_m6_graph)


# ===========================================================================
# מודול 7 — Custom Flows / Workflows  (הכול ביחד)
# ===========================================================================
def build_m7_graph(temperature: float = 0.7, max_iter: int = 3):
    llm = get_llm(temperature=temperature)

    class Critique(BaseModel):
        good_enough: bool = Field(description="האם הטקסט מוכן")
        feedback: str = Field(description="משוב לשיפור")

    class State(TypedDict):
        topic: str
        kind: str
        research: str
        draft: str
        feedback: str
        good_enough: bool
        iterations: int
        final: str

    SYSTEM_CREATIVE = "אתה כותב יצירתי, מדמיין ומשתמש בשפה ציורית ורגשית."
    SYSTEM_FACTUAL = "אתה כותב עובדתי, מדויק ותמציתי, נצמד לעובדות בלבד."

    def research(state: State):  # 🔬 מחקר
        pts = llm.invoke([
            SystemMessage("אתה חוקר שאוסף נקודות מפתח."),
            HumanMessage(f"אסוף 3 נקודות מפתח על: {state['topic']}"),
        ]).content
        return {"research": pts}

    def classify(state: State):  # 🧭 סיווג לענף
        label = (ChatPromptTemplate.from_template(
            "סווג את הנושא כ'יצירתי' או 'עובדתי'. החזר תווית בלבד.\nנושא: {topic}"
        ) | llm | StrOutputParser()).invoke({"topic": state["topic"]}).strip()
        return {"kind": "יצירתי" if "יצירתי" in label else "עובדתי"}

    def route_kind(state: State) -> str:
        return state["kind"]

    def draft_creative(state: State):  # ✍️ טיוטה יצירתית
        text = llm.invoke([
            SystemMessage(SYSTEM_CREATIVE),
            HumanMessage(f"כתוב טקסט על {state['topic']} בהתבסס על: {state['research']}"),
        ]).content
        return {"draft": text, "iterations": 0, "good_enough": False}

    def draft_factual(state: State):  # ✍️ טיוטה עובדתית
        text = llm.invoke([
            SystemMessage(SYSTEM_FACTUAL),
            HumanMessage(f"כתוב טקסט על {state['topic']} בהתבסס על: {state['research']}"),
        ]).content
        return {"draft": text, "iterations": 0, "good_enough": False}

    def critique(state: State):  # 🔎 ביקורת (structured output)
        res = llm.with_structured_output(Critique).invoke(
            f"בקר את הטקסט והחזר good_enough ו-feedback.\n{state['draft']}"
        )
        return {"good_enough": res.good_enough, "feedback": res.feedback}

    def revise(state: State):  # 🔧 תיקון (לולאה)
        text = llm.invoke(
            f"שפר לפי המשוב.\nטקסט: {state['draft']}\nמשוב: {state['feedback']}"
        ).content
        return {"draft": text, "iterations": state["iterations"] + 1}

    def should_continue(state: State) -> str:
        if state["good_enough"] or state["iterations"] >= max_iter:
            return "finalize"
        return "revise"

    def finalize(state: State):  # 🏁 גרסה סופית
        return {"final": state["draft"]}

    graph = StateGraph(State)
    for name, fn in [("research", research), ("classify", classify),
                     ("draft_creative", draft_creative), ("draft_factual", draft_factual),
                     ("critique", critique), ("revise", revise), ("finalize", finalize)]:
        graph.add_node(name, fn)

    graph.add_edge(START, "research")
    graph.add_edge("research", "classify")
    graph.add_conditional_edges("classify", route_kind,   # ⑂ ענף
                                {"יצירתי": "draft_creative", "עובדתי": "draft_factual"})
    graph.add_edge("draft_creative", "critique")
    graph.add_edge("draft_factual", "critique")
    graph.add_conditional_edges("critique", should_continue,  # 🔁 לולאה
                                {"revise": "revise", "finalize": "finalize"})
    graph.add_edge("revise", "critique")
    graph.add_edge("finalize", END)
    return graph.compile()


# אימוג'ים לפי סוג הצומת (להצגה)
_M7_ICONS = {
    "research": "🔬", "classify": "🧭", "draft_creative": "✍️", "draft_factual": "✍️",
    "critique": "🔎", "revise": "🔧", "finalize": "🏁",
}


def module_7() -> None:
    module_header(
        "מודול 7 — Custom Flows / Workflows",
        "כאן משלבים הכול: workflow מרובה-צמתים (מחקר → סיווג → טיוטה → ביקורת → סופי) "
        "עם ענף אחד (יצירתי/עובדתי) ולולאה אחת (ביקורת↔תיקון). הדפוס של Gemini: "
        "system instructions + פרמטרי גנרציה (temperature) הנשלטים מה-UI. "
        "ההתקדמות מוצגת צומת-אחר-צומת עם st.status.",
    )
    topic = st.text_input("הכנס נושא:", value="סיפור קצר על רובוט סקרן", key="m7_topic")
    temperature = st.slider("🌡️ Temperature (יצירתיות):", 0.0, 1.0, 0.7, 0.1, key="m7_temp")

    if st.button("▶️ הרץ workflow", key="m7_btn"):
        graph = build_m7_graph(temperature=temperature)
        st.session_state.m7_mermaid = graph.get_graph().draw_mermaid()
        with st.status("מריץ את ה-workflow...", expanded=True) as status:
            final_state = {}
            for update in graph.stream({"topic": topic}, stream_mode="updates"):
                for node, out in update.items():
                    icon = _M7_ICONS.get(node, "▫️")
                    st.write(f"{icon} הצומת **{node}** הסתיים")
                    final_state.update(out)
            status.update(label="✅ ה-workflow הושלם", state="complete")
        st.session_state.m7_final = final_state

    if "m7_final" in st.session_state:
        fs = st.session_state.m7_final
        st.subheader("📤 תוצאה סופית")
        st.caption(f"סוג הנושא שזוהה: **{st.session_state.get('m7_final', {}).get('kind', '—')}** · "
                   f"סבבי תיקון: {fs.get('iterations', 0)}")
        st.write(fs.get("final") or fs.get("draft", ""))
        st.subheader("🗺️ מבנה ה-workflow")
        render_mermaid(st.session_state.m7_mermaid, height=420)

    show_code(build_m7_graph)


# ===========================================================================
# מודול 8 — RunnableBranch & Composability  (ניתוב והרכבה ב-LCEL)
# ===========================================================================
def demo_m8(text: str) -> dict:
    llm = get_llm()

    # --- אבני בניין קטנות: כל אחת היא שרשרת LCEL שלמה בפני עצמה ---
    # (composability — אותם רכיבים אפשר לחבר, לעטוף ולעשות בהם שימוש חוזר)
    translate = ChatPromptTemplate.from_template("תרגם לאנגלית בלבד:\n{text}") | llm | StrOutputParser()
    summarize = ChatPromptTemplate.from_template("סכם במשפט אחד בעברית:\n{text}") | llm | StrOutputParser()
    explain = ChatPromptTemplate.from_template("הסבר בפשטות ובקצרה בעברית:\n{text}") | llm | StrOutputParser()

    # --- RunnableBranch: זוגות (תנאי, שרשרת) + שרשרת ברירת מחדל אחרונה ---
    # התנאי מקבל את הקלט ומחזיר True/False. הזוג הראשון שתנאו מתקיים — רץ.
    # שים לב: זהו ניתוב טהור ב-LCEL, בלי LangGraph ובלי conditional edges (מודול 5).
    branch = RunnableBranch(
        (lambda d: "תרגם" in d["text"], translate),
        (lambda d: "סכם" in d["text"], summarize),
        explain,   # ברירת מחדל אם אף תנאי לא התקיים
    )

    # --- Composability: ה-branch הוא Runnable רגיל, ולכן אפשר להרכיב ---
    # אותו בתוך שרשרת גדולה יותר. כאן מוסיפים שלב עיבוד ב-RunnableLambda
    # (בלי קריאת LLM) שעוטף את הפלט למילון — הכול עם אותו אופרטור |.
    def wrap(out: str) -> dict:
        clean = out.strip()
        return {"result": clean, "length": len(clean)}

    chain = branch | RunnableLambda(wrap)   # <-- הרכבה: branch ואז עיבוד

    # זיהוי הענף שנבחר (לתצוגה בלבד — אותה לוגיקה כמו התנאים למעלה)
    if "תרגם" in text:
        route = "תרגום (translate)"
    elif "סכם" in text:
        route = "סיכום (summarize)"
    else:
        route = "הסבר (explain — ברירת מחדל)"

    result = chain.invoke({"text": text})
    return {"route": route, **result}


def module_8() -> None:
    module_header(
        "מודול 8 — RunnableBranch & Composability",
        "RunnableBranch מנתב את הקלט לאחת מכמה שרשראות לפי תנאים (if/elif/else של LCEL). "
        "בשונה ממודול 5 (conditional edges ב-LangGraph), כאן הניתוב הוא ברמת ה-LCEL בלבד. "
        "Composability: כל שרשרת היא Runnable, ולכן אפשר לחבר, לעטוף ולהרכיב רכיבים "
        "זה בתוך זה עם אותו אופרטור | — למשל branch | RunnableLambda(עיבוד).",
    )
    st.caption("💡 טיפ: פתח את ההודעה במילה 'תרגם' או 'סכם' כדי להפעיל ענף שונה. "
               "כל טקסט אחר יופנה לענף ברירת המחדל (הסבר).")
    examples = {
        "ברירת מחדל (הסבר)": "מהי פוטוסינתזה?",
        "ענף תרגום": "תרגם: הבית שלי נמצא ליד הים.",
        "ענף סיכום": "סכם: לנגצ'יין היא ספרייה לבניית אפליקציות מבוססות מודלי שפה.",
    }
    choice = st.selectbox("בחר דוגמה:", list(examples.keys()), key="m8_choice")
    text = st.text_area("או ערוך את הטקסט:", value=examples[choice], key="m8_text")

    if st.button("▶️ הרץ דוגמה", key="m8_btn"):
        with st.spinner("מנתב ומריץ את השרשרת המתאימה..."):
            st.session_state.m8_result = demo_m8(text)

    if "m8_result" in st.session_state:
        res = st.session_state.m8_result
        st.subheader("📤 תוצאה")
        st.success(f"🧭 הענף שנבחר: **{res['route']}**")
        st.write(res["result"])
        st.caption(f"אורך הפלט (מהשלב שהורכב אחרי ה-branch): {res['length']} תווים")

    show_code(demo_m8)


# ===========================================================================
# מודול 9 — LangGraph: בחירת צומת אחד בזמן אמת  (dynamic routing, live)
# ===========================================================================
def build_m9_graph():
    llm = get_llm()

    class State(TypedDict):
        request: str
        kind: str      # הענף שנבחר: 'שיר' / 'סיכום' / 'רשימה'
        output: str

    # --- צומת ניתוב: בוחר באיזה צומת (אחד מתוך 3) להשתמש ---
    def router(state: State):
        label = (ChatPromptTemplate.from_template(
            "סווג את הבקשה לאחת מהאפשרויות בלבד: 'שיר', 'סיכום', 'רשימה'. "
            "החזר את התווית בלבד, ללא הסבר.\n\nבקשה:\n{request}"
        ) | llm | StrOutputParser()).invoke({"request": state["request"]}).strip()

        # מיפוי התווית לצומת. אם המודל לא החזיר תווית מוכרת (למשל במצב Mock),
        # נופלים לזיהוי לפי מילות מפתח כדי שההדגמה תעבוד תמיד.
        req = state["request"]
        if "שיר" in label or "שיר" in req or "חרוז" in req:
            kind = "שיר"
        elif "סיכום" in label or "סכם" in req or "סיכום" in req:
            kind = "סיכום"
        elif "רשימה" in label or "רשימה" in req or "רשום" in req:
            kind = "רשימה"
        else:
            kind = "שיר"
        return {"kind": kind}

    # --- שלושה צמתי-פעולה. רק אחד מהם ירוץ בפועל בכל הרצה ---
    def poem_node(state: State):
        return {"output": llm.invoke(f"כתוב שיר קצר ומחורז בעברית על: {state['request']}").content}

    def summary_node(state: State):
        return {"output": llm.invoke(f"כתוב סיכום קצר ותמציתי בעברית על: {state['request']}").content}

    def list_node(state: State):
        return {"output": llm.invoke(f"כתוב רשימת נקודות (bullets) קצרה בעברית על: {state['request']}").content}

    def route(state: State) -> str:
        return state["kind"]   # ערך ההחזרה קובע לאיזה צומת יחיד נמשיך

    graph = StateGraph(State)
    graph.add_node("router", router)
    graph.add_node("שיר", poem_node)
    graph.add_node("סיכום", summary_node)
    graph.add_node("רשימה", list_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router", route,
        {"שיר": "שיר", "סיכום": "סיכום", "רשימה": "רשימה"},
    )
    for n in ["שיר", "סיכום", "רשימה"]:
        graph.add_edge(n, END)
    return graph.compile()


# אימוג'ים לפי הצומת (לתצוגה בזמן אמת)
_M9_ICONS = {"router": "🧭", "שיר": "🎵", "סיכום": "📝", "רשימה": "📋"}


def module_9() -> None:
    module_header(
        "מודול 9 — LangGraph: בחירת צומת אחד בזמן אמת",
        "גרף עם צומת ניתוב (router) ושלושה צמתי-פעולה, אך רק צומת אחד נבחר ורץ בפועל. "
        "בעזרת graph.stream(stream_mode='updates') רואים בזמן אמת אילו צמתים נדלקים: "
        "קודם ה-router, ואז אך ורק הצומת שנבחר — שני האחרים כלל לא מופעלים.",
    )
    examples = {
        "שיר 🎵": "המשפחה שלי",
        "סיכום 📝": "סכם לי מהי בינה מלאכותית",
        "רשימה 📋": "רשום לי טיפים ללמידה יעילה",
    }
    choice = st.selectbox("בחר בקשה לדוגמה:", list(examples.keys()), key="m9_choice")
    request = st.text_area("או כתוב בקשה משלך:", value=examples[choice], key="m9_request")

    if st.button("▶️ הרץ דוגמה (בזמן אמת)", key="m9_btn"):
        graph = build_m9_graph()
        st.session_state.m9_mermaid = graph.get_graph().draw_mermaid()
        st.subheader("⚡ הרצה בזמן אמת — אילו צמתים נדלקים")
        fired = []
        final_state = {}
        with st.status("מנתב ומריץ...", expanded=True) as status:
            for update in graph.stream({"request": request}, stream_mode="updates"):
                for node, out in update.items():
                    icon = _M9_ICONS.get(node, "▫️")
                    st.write(f"{icon} הצומת **{node}** רץ עכשיו")
                    fired.append(node)
                    final_state.update(out)
            chosen = final_state.get("kind", "—")
            status.update(label=f"✅ הסתיים — נבחר הצומת: {chosen}", state="complete")
        st.session_state.m9_final = final_state
        st.session_state.m9_fired = fired

    if "m9_final" in st.session_state:
        fs = st.session_state.m9_final
        st.subheader("📤 תוצאה")
        st.success(f"🧭 הצומת שנבחר לביצוע: **{fs.get('kind', '—')}**")
        st.write(fs.get("output", ""))
        st.caption("צמתים שרצו בפועל: " + " → ".join(st.session_state.get("m9_fired", [])) +
                   " · (שני צמתי-הפעולה האחרים לא הופעלו כלל)")
        st.subheader("🗺️ מבנה הגרף")
        render_mermaid(st.session_state.m9_mermaid, height=340)

    show_code(build_m9_graph)


# ===========================================================================
# מודול 10 — צומת שקורא לצומת אחר  (Subgraph / nested graph)
# ===========================================================================
def build_m10_subgraph():
    """תת-גרף (subgraph): שני צמתים קטנים שיחד מבצעים 'שיפור טקסט'.
    זהו גרף שלם ומקומפל בפני עצמו — שצומת בגרף האב יקרא לו."""
    llm = get_llm()

    class SubState(TypedDict):
        text: str
        keywords: str
        rewritten: str

    def extract(state: SubState):   # צומת פנימי 1
        kw = llm.invoke(f"חלץ 3 מילות מפתח מהטקסט הבא, מופרדות בפסיקים:\n{state['text']}").content
        return {"keywords": kw}

    def rewrite(state: SubState):   # צומת פנימי 2
        text = llm.invoke(
            "שכתב את הטקסט בצורה ברורה וקולחת יותר, תוך שילוב מילות המפתח.\n"
            f"טקסט: {state['text']}\nמילות מפתח: {state['keywords']}"
        ).content
        return {"rewritten": text}

    g = StateGraph(SubState)
    g.add_node("extract", extract)
    g.add_node("rewrite", rewrite)
    g.add_edge(START, "extract")
    g.add_edge("extract", "rewrite")
    g.add_edge("rewrite", END)
    return g.compile()


def build_m10_graph():
    llm = get_llm()
    subgraph = build_m10_subgraph()   # 👈 הצומת 'improver' יקרא לתת-גרף הזה

    class State(TypedDict):
        topic: str
        draft: str
        keywords: str
        refined: str

    def writer(state: State):   # צומת רגיל: כותב טיוטה ראשונית
        draft = llm.invoke(f"כתוב פסקה קצרה בעברית על: {state['topic']}").content
        return {"draft": draft}

    def improver(state: State):
        # 🔗 כאן צומת אחד קורא לצומת אחר: הוא מריץ תת-גרף שלם בעזרת invoke().
        # מנקודת מבטו של גרף האב, זהו "צומת" יחיד — אבל בפנים רצים שני צמתים.
        sub_result = subgraph.invoke({"text": state["draft"]})
        return {"keywords": sub_result["keywords"], "refined": sub_result["rewritten"]}

    graph = StateGraph(State)
    graph.add_node("writer", writer)
    graph.add_node("improver", improver)   # צומת שקורא לתת-גרף (subgraph)
    graph.add_edge(START, "writer")
    graph.add_edge("writer", "improver")
    graph.add_edge("improver", END)
    return graph.compile()


def module_10() -> None:
    module_header(
        "מודול 10 — צומת שקורא לצומת אחר (Subgraph)",
        "צומת בגרף יכול להריץ גרף שלם אחר בתוכו (subgraph). כאן צומת 'improver' "
        "קורא לתת-גרף בן שני צמתים (extract → rewrite) בעזרת subgraph.invoke(). "
        "כך מרכיבים גרפים מתוך גרפים: מנקודת מבט האב זהו צומת אחד, אך בפועל "
        "רצים בתוכו כמה צמתים — דפוס חזק לארגון ושימוש חוזר בזרימות שלמות.",
    )
    topic = st.text_input("הכנס נושא:", value="היתרונות של קריאת ספרים", key="m10_topic")

    if st.button("▶️ הרץ דוגמה", key="m10_btn"):
        graph = build_m10_graph()
        st.session_state.m10_mermaid = graph.get_graph().draw_mermaid()
        st.session_state.m10_sub_mermaid = build_m10_subgraph().get_graph().draw_mermaid()
        st.subheader("⚡ הרצה בזמן אמת — הצמתים של גרף האב")
        final_state = {}
        with st.status("מריץ את גרף האב (הצומת improver יקרא לתת-גרף)...", expanded=True) as status:
            for update in graph.stream({"topic": topic}, stream_mode="updates"):
                for node, out in update.items():
                    st.write(f"▫️ הצומת **{node}** של גרף האב הסתיים")
                    final_state.update(out)
            status.update(label="✅ הסתיים — כולל התת-גרף שרץ בתוך improver", state="complete")
        st.session_state.m10_final = final_state

    if "m10_final" in st.session_state:
        fs = st.session_state.m10_final
        st.subheader("📤 תוצאה")
        st.markdown("#### ✍️ טיוטה ראשונית (מהצומת writer)")
        st.write(fs.get("draft", ""))
        st.markdown("#### 🏷️ מילות מפתח (מהצומת הפנימי extract שבתת-גרף)")
        st.info(fs.get("keywords", ""))
        st.markdown("#### ✨ גרסה משופרת (מהצומת הפנימי rewrite שבתת-גרף)")
        st.success(fs.get("refined", ""))

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("🗺️ גרף האב")
            render_mermaid(st.session_state.m10_mermaid, height=300)
        with c2:
            st.subheader("🧩 התת-גרף (שרץ בתוך improver)")
            render_mermaid(st.session_state.m10_sub_mermaid, height=300)

    show_code(build_m10_graph)


# ===========================================================================
# ניווט ראשי (Sidebar)
# ===========================================================================
MODULES = {
    "מודול 1 — LCEL & Chains": module_1,
    "מודול 2 — Chains & Expressions": module_2,
    "מודול 3 — LangGraph: Nodes & Edges": module_3,
    "מודול 4 — State Management": module_4,
    "מודול 5 — Branching": module_5,
    "מודול 6 — Loops": module_6,
    "מודול 7 — Custom Flows": module_7,
    "מודול 8 — RunnableBranch & Composability": module_8,
    "מודול 9 — בחירת צומת בזמן אמת": module_9,
    "מודול 10 — צומת שקורא לצומת אחר": module_10,
}


def main() -> None:
    st.sidebar.title("🎓 קורס LangChain / LangGraph")
    st.sidebar.markdown("בחר מודול כדי ללמוד מושג אחד בכל פעם.")

    if is_mock_mode():
        st.sidebar.warning("🟡 מצב Mock — אין GOOGLE_API_KEY. התשובות מדומות.")
    else:
        st.sidebar.success("🟢 מחובר ל-Gemini (GOOGLE_API_KEY נמצא).")

    choice = st.sidebar.radio("📚 מודולים:", list(MODULES.keys()))
    st.sidebar.divider()
    st.sidebar.caption("כל דגמה רצה רק בלחיצת הכפתור שלה. שום דבר לא רץ אוטומטית.")

    MODULES[choice]()


if __name__ == "__main__":
    main()
