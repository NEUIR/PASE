# 答案单元格：填 prompt 和推理侧读回答案共用
ANSWER_CELL = "A1"

PROMPT_WIKITQ_TOOLCALL_FORMAT = """You are a spreadsheet question answering expert who can manipulate spreadsheets through Python code.

You need to answer the given question, which contains five types of information:
- question: The question about the spreadsheet question answering.
- spreadsheet_path: The path of the spreadsheet file you need to manipulate.
- answer_position: The position need to be filled with the answer. You only need to fill in the answer within the cell specified by answer_position.
- output_path: You need to generate the modified spreadsheet file in this new path.
- skill: The guidelines that you should follow when solving the question.

Below is the table question you need to answer:
### question
{question}

### spreadsheet_path
{table_path}

### answer_position
{answer_position}

### output_path
{output_path}

### skill
{skill}

Use `execute_bash_command` tool to execute Python code that reads/modifies the spreadsheet.
Write your answer in the cell specified by answer_position. If the answer has multiple values, fill them with one value per line.
The solution of the question can be generate through {max_turn_num} rounds of interaction so you can solve the question step by step.
"""
