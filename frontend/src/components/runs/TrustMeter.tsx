import { percent } from "../../utils/format";

/** A thin score bar with the percentage beside it. `tone` follows the run status. */
export default function TrustMeter({ score, tone }: { score: number | null | undefined; tone: "verified" | "unverified" | "unscored" }) {
  const width = score === null || score === undefined ? 0 : Math.max(0, Math.min(1, score)) * 100;
  return (
    <span className={`trust-meter trust-meter-${tone}`} role="img" aria-label={`Average groundedness ${percent(score)}`}>
      <span className="trust-meter-track"><span style={{ width: `${width}%` }} /></span>
      <span className="trust-meter-value">{percent(score)}</span>
    </span>
  );
}
