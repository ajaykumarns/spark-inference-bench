"""One-file offline dashboard. No CDN, server, or access to an inference endpoint."""
import json
from importlib.resources import files


def render(data):
    if data.get('schema_version') != 1 or not isinstance(data.get('rows'),list):
        raise ValueError('Expected a sparkbench comparison with schema_version=1')
    encoded = json.dumps(data,ensure_ascii=True,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    template = files('sparkbench').joinpath('assets/dashboard.html').read_text()
    return template.replace('/*__SPARKBENCH_DATA__*/',encoded)
