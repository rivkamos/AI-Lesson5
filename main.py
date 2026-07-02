from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
#הגדרת רכיבים 
prompt = ChatPromptTemplate.from_template(
" {question}:ענה בעברית על"
)

model = ChatOpenAI(model="gpt-4o")
parser = StrOutputParser()
# operator | חיבור עם - LCEL #
chain = prompt | model | parser
# הרצה
result = chain.invoke({"question": "זה מה LLM?"})