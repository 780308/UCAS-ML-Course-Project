# External intake and device decision

The source reader checked metadata and access without admitting external media. The extension required cleared provenance, training-only assignment and residual need. The original 30-second baseline takes priority.

## SANPO-Real

The [original release](https://github.com/google-research-datasets/sanpo_dataset/blob/11faca999b5c223b804cd3196541a1427834918b/README.md) states CC BY 4.0. The public [training list](https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real/splits/train_session_ids.txt) has 560 distinct session IDs. No ID was shared with the 141 test sessions. Multiple cameras are the same walk. A session split cannot certify route separation. The two examined head-left image inventories each contain a 450-frame prefix at 15 fps. They cost about 1.52 GB and 1.61 GB respectively before any geometry. Shorter clips exist. The retained plan takes one real head-left stream per admitted session, with attribution and transformations recorded, grouping all matching routes and views.

For future pose work explicitly use the corrected pose file named in the README. The [original reader](https://github.com/google-research-datasets/sanpo_dataset/blob/11faca999b5c223b804cd3196541a1427834918b/sanpo_dataset/lib/common.py#L488-L503) can select the older filename. Both test prefixes of training sessions have pose gaps and missing first anchors. Camera calibration, mask availability, timestamps, overlap and registration remain to be checked before use.

## UrbanEgo

The [release record](https://zenodo.org/records/23062929) lists eight run archives under CC BY 4.0. The file interfaces tested from the lab returned HTTP 403. Repeated routes, approximate synchronization and no published independent split require further work. Group repeated routes, check remaining identity information and strip audio before any admission.

Neither inventory establishes permission to redistribute the project's course videos. Neither external dataset contributes to the baseline or the comparison. No external training media, perception workers, official training instances or validation examples were needed for the registered cached tasks.
