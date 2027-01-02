"""The SVG helpers of the site's figures: one copy, in code/deepseek/figlib.py."""
import importlib.util
from pathlib import Path
_s = importlib.util.spec_from_file_location('figlib_base', Path(__file__).resolve().parents[1] / 'deepseek/figlib.py')
_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})
