# Historical regression replay

Run `python replay.py BUNDLE_PATH`, where `BUNDLE_PATH` is a directory or ZIP archive containing `case1_*.json`, `case2_*.json`, and `case3_*.json` plus a `*_manifest_sha256.json` or `*_LOCK_READY.json` hash receipt. Parent lock receipts are also discovered for directory inputs. All three case files must match their recorded SHA-256 hashes.

The historical bundle exits `1` with four blocked assertions and two positive controls. Exit `0` means all six public predicates passed; exit `2` means the input was missing, corrupted, or was not a bundle. The replay checks numerical extraction and the stronger universal reading of the 235 K claim. It does not authorize a release. Future runs must bind their own parameters, claims, thresholds, and reference records before computation.
