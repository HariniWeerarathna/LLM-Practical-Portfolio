from pathlib import Path

DEFAULT_SAVE_DIRECTORY = Path(r"D:\MSC AI")
DEFAULT_SAVE_DIRECTORY.mkdir(parents=True, exist_ok=True)


def write_notepad_text(text: str) -> str:
    from agent import open_notepad_and_write

    return open_notepad_and_write.invoke({"text": text})


def create_text_file(file_path: str, content: str) -> str:
    from agent import create_file

    return create_file.invoke({"file_path": file_path, "content": content})
