import subprocess


def tracked_files_matching(pattern, *paths):
    result = subprocess.run(
        ["git", "grep", "-lE", pattern, "--", *paths], capture_output=True, text=True
    )
    assert result.returncode in (0, 1), result.stderr
    return result.stdout.split()


def test_no_groq_key_in_tracked_files():
    assert tracked_files_matching("gsk_[A-Za-z0-9]{20,}") == []


def test_retired_model_is_gone():
    assert tracked_files_matching("llama-3.1-8b-instant", "src") == []
