from src.prompt_loader import load_prompt


def test_prompt_v1_has_required_keys():
    prompt = load_prompt("src/prompts/answer_prompt_v1.yaml")
    assert "system" in prompt
    assert "user_template" in prompt
    assert "{context}" in prompt["user_template"]
    assert "{question}" in prompt["user_template"]
