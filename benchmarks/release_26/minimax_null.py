"""Identity check of the legacy adversarial search on quantum hypotheses."""
import argparse
from pathlib import Path

from column_panel import installed_wheel, atomic_write_json, sha256_file
from kane3d.discovery.minimax import protocols as P


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sha")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    wh = installed_wheel(args.wheel, args.sha)
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = []
    for zone in ("A2", "A1", "A3", "A4"):
        h, _ = P.canonical_zone_hypothesis_pair(zone)
        for protocol in (P.ProtocolB2ConjugatePixel(), P.NaiveSingleMesaDCProtocol(),
                         P.ProtocolB1WeibullMesa()):
            c = P.compute_minimax_separability(protocol, h, h, "identity_"+zone, seed=26123000)
            rows.append(dict(zone=zone, protocol=c.protocol_id, distance=c.delta_sep,
                             score=c.sep_over_sigma, pass_gate=c.passed_3sigma_gate,
                             notes=c.falsification_notes))
            print(zone, c.protocol_id, c.sep_over_sigma, c.passed_3sigma_gate, flush=True)
    atomic_write_json(args.out, dict(verified=wh, script=sha256_file(Path(__file__)), rows=rows,
                                     all_zero=all(r["score"] == 0. for r in rows)))


if __name__ == "__main__":
    main()
