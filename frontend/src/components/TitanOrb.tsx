import type { AssistantState } from "../types/chat";

interface TitanOrbProps {
  state: AssistantState;
  size?: number;
}

export function TitanOrb({ state }: TitanOrbProps): JSX.Element {
  return (
    <div className={`orb-scene orb-${state}`} data-titan-orb aria-hidden="true">
      <div className="orb-container">
        {/* Ambient glow */}
        <div className="orb-ambient" />

        {/* Outer energy shell */}
        <div className="orb-shell shell-1" />
        <div className="orb-shell shell-2" />
        <div className="orb-shell shell-3" />

        {/* Rotating orbital rings */}
        <div className="orb-ring ring-1">
          <div className="ring-arc" />
        </div>
        <div className="orb-ring ring-2">
          <div className="ring-arc" />
        </div>
        <div className="orb-ring ring-3">
          <div className="ring-arc" />
        </div>

        {/* Core holographic sphere */}
        <div className="orb-core">
          <div className="core-layer core-outer" />
          <div className="core-layer core-middle" />
          <div className="core-layer core-inner" />
          <div className="core-highlight" />
        </div>

        {/* Particles */}
        <div className="orb-particles">
          <span className="p p1" />
          <span className="p p2" />
          <span className="p p3" />
          <span className="p p4" />
          <span className="p p5" />
          <span className="p p6" />
          <span className="p p7" />
          <span className="p p8" />
        </div>

        {/* Bloom */}
        <div className="orb-bloom" />
      </div>

      <div className="orb-state-label">
        <span className="orb-state-dot" />
        <span className="orb-state-text">{state.toUpperCase()}</span>
      </div>
    </div>
  );
}

// Tiny orb for header / compact usage
export function TitanOrbMini({ state }: { state: AssistantState }): JSX.Element {
  return <span className={`orb-mini orb-${state}`} data-titan-orb aria-hidden="true" />;
}
