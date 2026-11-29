PROMPT_SKILL_TOOLCALL_FORMAT = """You are a spreadsheet expert who can manipulate spreadsheets through Python code.

You need to solve the given spreadsheet manipulation question, which contains five types of information:
- instruction: The question about spreadsheet manipulation.
- spreadsheet_path: The path of the spreadsheet file you need to manipulate.
- answer_position: The position need to be modified or filled. You only need to modify or fill in values within the cell range specified by answer_position.
- output_path: You need to generate the modified spreadsheet file in this new path.
- skill: The guidelines that you should follow when solving the question.

Below is the spreadsheet manipulation question you need to solve:
### instruction
{instruction}

### spreadsheet_path
{spreadsheet_path}

### answer_position
{answer_position}

### output_path
{output_path}

### skill
{skill}

Use `execute_bash_command` tool to execute Python code that reads/modifies the spreadsheet.
The solution of the question can be generate through {max_turn_num} rounds of interaction so you can solve the complex instruction step by step.
"""
