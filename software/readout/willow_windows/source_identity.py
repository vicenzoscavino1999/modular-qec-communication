"""Verify the source bound to selection.json before the directory was renamed."""
from hashlib import sha256

def design_source(path):
    program = path.read_bytes()
    prefix = b"from source_identity import design_source\nOLD=HERE.parent/'willow'"
    assert program.count(prefix) == 1
    assert program.count(b'design_source(Path(__file__))') == 2
    source = program.replace(prefix, b"OLD=HERE.parent/'1D'")
    source = source.replace(b'design_source(Path(__file__))', b'sha(Path(__file__))')
    return sha256(source).hexdigest()
