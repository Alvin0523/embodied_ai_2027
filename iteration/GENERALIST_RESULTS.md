# Experiment record, 29 December 2026 SGT

The benchmark is a continuous learned rollout from an official reset for up to 45,000 simulator ticks. A short preview answers a narrower question about approach and contact. A restored-state trial can isolate one skill, but it starts with physical progress supplied by a demonstration. Scripted and assisted trials are excluded from the benchmark.

| Observation | Decision |
|---|---|
| The original 16-demonstration policy finished one episode at 1/13. Some short unassisted trials reached 2/13 by opening the lid. | Keep full episodes, previews and restored tests in different tables. |
| Across 802 training demonstrations the robot started at one pose. The evaluation simulator varies robot and sponge positions. Most measured approaches face the chamber, with more than one successful reach distance. | Use measured base and tool motion as learned inputs. Avoid forcing a single parking position. |
| A uniform continuation reached stable opening in three of four first previews but produced wrist targets several metres from the tracked wrist. The repeat had one stable opening in two starts. | Require physical tracking and matched repeat trials before advancing a model. |
| Closer supervision of the measured pose reduced target drift. A diagnostic that concentrated on one demonstration improved early right wrist error on that demonstration from 230 to 52 mm and worsened it on a development demonstration from 82 to 242 mm. | Keep rehearsal across the full training split. Separate different reaching styles in a controlled comparison. |
| The measured and rotation variants of an opening-support experiment each had one brief lift in two starts and zero stable openings. | A brief lift does not clear the stage. Check finger orientation, contact geometry and grip timing. |
| The first public-sensor model trained on all 802 episodes. It achieved zero stable openings in two 1,200-tick previews and issued no right close in either. The two independent tool-based estimates agreed to within two micrometres. | Sensor consistency alone did not fix the behavior. Compare matched start perturbations and consistent movement families. |
| Two trajectory variants encountered a CUDA error in final validation. | Retain these as failures. Save an intermediate copy before validation and validate in smaller batches for the repeat. |

The initial video-versus-action timing check found one action per 50 Hz tick, even when the demonstration media was encoded at 30 fps. See the [pilot record](README.md) and [whole-task protocol](GENERALIST.md). The source snapshot contains no recordings. Wiping, replacement, closure and the complete sequence remain unverified in an uninterrupted learned rollout.
