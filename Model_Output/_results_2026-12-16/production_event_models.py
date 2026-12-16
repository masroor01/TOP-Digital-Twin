"""Event-classifier evaluation (Script 72) with the PRODUCTION forecasts as the regression rivals (16 Dec 2026). No model is fitted.

Script 72 is imported unchanged. The classifiers (M0E, LAY) are the ones trained directly on the events and saved in
../_event_runs; they do not depend on the regression target. Only the regression rivals M0reg and M6reg are replaced, by the
production-mix forecasts of production_decision_value.py, and the output folder is changed.
Run: python Model_Output/_results_2026-12-16/production_event_models.py
"""
import importlib.util, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); M = os.path.dirname(HERE)
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location('pdv', os.path.join(HERE, 'production_decision_value.py'))
src = open(os.path.join(HERE, 'production_decision_value.py'), encoding='utf-8').read().replace('s70.main()', 'pass')
ns = {'__file__': os.path.join(HERE, 'production_decision_value.py')}; exec(compile(src, 'pdv', 'exec'), ns)
spec72 = importlib.util.spec_from_file_location('s72', os.path.join(os.path.dirname(M), 'scripts', '72_Event_Model_Evaluation.py'))
s72 = importlib.util.module_from_spec(spec72); spec72.loader.exec_module(s72)
s72.s70.load_predictions = ns['load_production']
s72.OUT = HERE
s72.main()
