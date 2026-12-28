"""Run the unchanged V10 fit with an independently pinned measured-origin configuration."""
import os
import generalist_late_data as data
if __name__=='__main__':
    name='night-generalist-load-measured'
    assert __debug__ and os.environ['ECM_EXPERIMENT']==name
    # Local process only. The shared source and prior experiment remain frozen.
    data.DEST=data.R/name
    from night_generalist_late_fit import main
    main()

