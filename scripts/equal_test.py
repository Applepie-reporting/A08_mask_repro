"""Apply the 41-position calibration to the unchanged original five captures."""
from equal_radius import DEST
from mask_run import run
import mask_eval

if __name__=='__main__':
    run(DEST,41)
    mask_eval.OUT=DEST
    mask_eval.evaluate(41)
