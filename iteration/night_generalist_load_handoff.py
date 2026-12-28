"""Training-only matched sampler around the shared measured continuation."""
import os,functools
import generalist_late_data as data
from generalist_late_measured_contrast import STUDY,extend,contrast
if __name__=='__main__':
    assert __debug__ and os.environ['ECM_EXPERIMENT']==STUDY.name
    index=int(os.environ['SLURM_ARRAY_TASK_ID']);assert index in (0,1)
    data.DEST=STUDY
    import night_generalist_late_fit as fit
    # Keep the frozen objective and serialization. These process-local
    # bindings only supply the two additional offline query cohorts.
    fit.build=extend
    fit.matched=functools.partial(contrast,arm=index)
    fit.main()

