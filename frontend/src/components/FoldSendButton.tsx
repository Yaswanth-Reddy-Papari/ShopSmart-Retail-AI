"use client";

import { Check, AlertTriangle, Loader2, type LucideIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import FoldSendOrig from "./vendor/FoldSendOrig.jsx";
import { useTheme } from "./ThemeProvider";

export interface FoldSendActionProps {
  label: string;
  pendingLabel?: string;
  successLabel?: string;
  retryLabel?: string;
  onSend: () => Promise<unknown> | void;
  onSuccess?: () => void;
  onError?: (reason: unknown) => void;
  width?: number;
  height?: number;
  radius?: number;
  disabled?: boolean;
  className?: string;
}

/**
 * Direct integration of the ORIGINAL supplied FoldSend component with exact
 * 480ms fold, 570ms flight, 1700ms reset timings, origami wing SVG morph, and theme colors.
 */
export function FoldSendAction({
  label,
  pendingLabel = "Working",
  successLabel = "Done",
  retryLabel = "Try again",
  onSend,
  onSuccess,
  onError,
  width = 188,
  height = 48,
  radius = 15,
  disabled = false,
  className = "",
}: FoldSendActionProps) {
  const { theme } = useTheme();
  return (
    <FoldSendOrig
      onSend={onSend}
      onSuccess={onSuccess}
      onError={onError}
      label={label}
      pendingLabel={pendingLabel}
      successLabel={successLabel}
      retryLabel={retryLabel}
      background={theme.vars.primary}
      color={theme.id === "crimson-forest" ? "#ffffff" : theme.vars.background}
      successColor={theme.id === "crimson-forest" ? "#8cd8b6" : "#0b0b0c"}
      errorColor={theme.id === "crimson-forest" ? "#f29b91" : "#7f1d1d"}
      width={width}
      height={height}
      radius={radius}
      foldDuration={480}
      flightDuration={570}
      resetDelay={1700}
      disabled={disabled}
      className={`shopsmart-fold-send${className ? ` ${className}` : ""}`}
    />
  );
}

type Phase = "idle" | "folding" | "flying" | "success" | "error";

export interface AnimatedActionButtonProps {
  label: string;
  loadingLabel?: string;
  successLabel?: string;
  errorLabel?: string;
  icon: LucideIcon;
  successIcon?: LucideIcon;
  variant?: "primary" | "secondary" | "danger";
  size?: "default" | "compact";
  type?: "button" | "submit";
  disabled?: boolean;
  onAction?: () => Promise<unknown> | void;
  className?: string;
  ariaLabel?: string;
}

/**
 * Contextual secondary action button sharing FoldSend's motion language
 * (480ms fold, 570ms flight, 1700ms reset) with action-specific Lucide icons.
 */
export function AnimatedActionButton({
  label,
  loadingLabel,
  successLabel = "Done",
  errorLabel = "Retry",
  icon: Icon,
  successIcon: SuccessIcon = Check,
  variant = "primary",
  size = "default",
  type = "button",
  disabled = false,
  onAction,
  className = "",
  ariaLabel,
}: AnimatedActionButtonProps) {
  const [phase, setPhase] = useState<Phase>("idle");
  const busyRef = useRef(false);
  const timersRef = useRef<number[]>([]);

  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      timers.forEach((id) => window.clearTimeout(id));
    };
  }, []);

  const scheduleReset = (delay = 1700) => {
    const id = window.setTimeout(() => {
      setPhase("idle");
      busyRef.current = false;
    }, delay);
    timersRef.current.push(id);
  };

  const runAction = async (e: React.MouseEvent<HTMLButtonElement>) => {
    if (!onAction) return;
    e.preventDefault();
    if (disabled || busyRef.current) return;

    busyRef.current = true;
    setPhase("folding");

    const flightTimer = window.setTimeout(() => {
      setPhase((prev) => (prev === "folding" ? "flying" : prev));
    }, 480);
    timersRef.current.push(flightTimer);

    try {
      await onAction();
      window.clearTimeout(flightTimer);
      setPhase("success");
      scheduleReset(1700);
    } catch {
      window.clearTimeout(flightTimer);
      setPhase("error");
      scheduleReset(1700);
    }
  };

  const isBusy = phase === "folding" || phase === "flying";
  const heightClass = size === "compact" ? "h-9 px-3.5 text-xs" : "h-[46px] px-5 text-sm";
  const variantClass =
    variant === "secondary"
      ? "fold-btn-secondary"
      : variant === "danger"
      ? "fold-btn-danger"
      : "";

  return (
    <span className={`fold-btn-shell ${className}`}>
      <button
        type={type}
        disabled={disabled || isBusy}
        onClick={onAction ? runAction : undefined}
        aria-label={ariaLabel || label}
        className={`fold-btn-body ${variantClass} ${heightClass}`}
      >
        {(phase === "folding" || phase === "flying") && (
          <span className="fold-btn-flap animate-fold-flap" aria-hidden="true" />
        )}
        <span className={`inline-flex items-center justify-center ${phase === "flying" ? "animate-fold-flight" : ""}`}>
          {isBusy ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : phase === "success" ? (
            <SuccessIcon className="h-4 w-4" />
          ) : phase === "error" ? (
            <AlertTriangle className="h-4 w-4" />
          ) : (
            <Icon className="h-4 w-4" />
          )}
        </span>
        <span className="whitespace-nowrap">
          {isBusy ? loadingLabel || label : phase === "success" ? successLabel : phase === "error" ? errorLabel : label}
        </span>
      </button>
    </span>
  );
}
