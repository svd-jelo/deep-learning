import textwrap

ROLE_LABELS = {
    'human': 'Human Message',
    'ai': 'Ai Message',
    'tool': "Tool Message",
    'system': "System Message"
}

def pretty_print_clean(msg, width: int = 80) -> None:
    label = ROLE_LABELS.get(getattr(msg, "type", ""), msg.__class__.__name__)
    header = f" {label} ".center(width, "=")
    print(f"\n\033[1m{header}\033[0m\n")

    if isinstance(msg.content, str):
        body = msg.content

    elif isinstance(msg.content, list):
        body = '\n\n'.join(
            block['text']
            for block in msg.content
            if isinstance(block, dict) and block.get("type") == 'text' and 'text' in block
        )

    else:
        body = str(msg.content)

    if body:
        wrapped_paragraphs = [
            textwrap.fill(para, width=width) if para.strip() else ""
            for para in body.split("\n")
        ]
        print("\n".join(wrapped_paragraphs))

    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        print("\nTool Calls:")
        for tc in tool_calls:
            print(f" {tc.get('name')} ({tc.get('id')})")
            print(f"   Args: {tc.get('args')}")