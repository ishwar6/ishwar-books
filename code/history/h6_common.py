"""Shared by the scripts of source 6: a log that is printed and saved, JSON results, the heavy-job lock."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'papers', 'deepseek-v32'))
import common
from common import heavy, timer
HERE = os.path.dirname(os.path.abspath(__file__))
common.RESULTS = os.path.join(HERE, 'results')
from common import Log, save
