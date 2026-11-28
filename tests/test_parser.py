from src.commands.parser import Action, parse, refine


def test_open_chrome_alone():
    assert parse("Open Chrome.").action is Action.OPEN_BROWSER


def test_navigate_each_site():
    cases = {
        "Open ChatGPT.": "chatgpt",
        "Go to Gemini.": "gemini",
        "Open the AWS website.": "aws",
        "Open the AWS console.": "aws_console",
        "pull up google gemini": "gemini",
        "hey assistant, please open chat gpt": "chatgpt",
        "open chrome and go to gemini": "gemini",
    }
    for spoken, key in cases.items():
        command = parse(spoken)
        assert command.action is Action.NAVIGATE, spoken
        assert command.site.key == key, spoken


def test_question_is_refined_not_invented():
    command = parse("Go to Gemini and ask what is the current US federal interest rate.")
    assert command.action is Action.TYPE_PROMPT
    assert command.site.key == "gemini"
    assert not command.verbatim
    assert command.prompt.startswith("What is the current US federal interest rate?")
    assert "source" in command.prompt.lower()


def test_dictated_prompt_is_verbatim():
    command = parse("Open ChatGPT and type: Explain how Redis caching works.")
    assert command.action is Action.TYPE_PROMPT
    assert command.site.key == "chatgpt"
    assert command.verbatim
    assert command.prompt == "Explain how Redis caching works"


def test_enter_this_prompt_phrasing():
    command = parse("Go to Gemini and enter this prompt: Analyze the current US economy.")
    assert command.action is Action.TYPE_PROMPT
    assert command.site.key == "gemini"
    assert command.verbatim
    assert command.prompt == "Analyze the current US economy"


def test_refinement_can_be_disabled():
    command = parse("ask gemini what is inflation", refine_prompts=False)
    assert command.prompt == "what is inflation"


def test_bare_aws_is_ambiguous():
    command = parse("Open AWS.")
    assert command.action is Action.CLARIFY
    assert {s.key for s in command.candidates} == {"aws", "aws_console"}


def test_unknown_site_is_refused():
    command = parse("Open my banking portal.")
    assert command.action is Action.CLARIFY
    assert not command.candidates


def test_prompt_without_a_site_asks_which():
    command = parse("type: hello there")
    assert command.action is Action.CLARIFY
    assert "which website" in command.reason.lower()


def test_prompt_verb_with_no_text_asks_again():
    for spoken in ("Open Gemini and ask", "Open Gemini and type:   "):
        command = parse(spoken)
        assert command.action is Action.CLARIFY, spoken
        assert "no text followed" in command.reason


def test_empty_input():
    assert parse("   ").action is Action.CLARIFY


def test_refine_leaves_statements_alone():
    assert refine("explain how redis caching works") == "Explain how redis caching works."
    assert refine("what is Redis") == "What is Redis?"
    assert refine("what is the latest interest rate").endswith("and the source.")
    assert refine("buy milk") == "Buy milk."
