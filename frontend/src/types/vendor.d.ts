declare module "*/vendor/AeroShards.jsx" {
  import type { CSSProperties, ComponentType } from "react";
  export interface AeroShardsProps {
    shardColor?: string;
    accentColor?: string;
    backgroundColor?: string;
    lightMode?: boolean;
    placement?: "full" | "left" | "right" | "center";
    material?: "glass" | "chrome";
    markers?: "plus" | "dots" | "none";
    count?: number;
    shardSize?: number;
    spread?: number;
    twist?: number;
    billow?: number;
    speed?: number;
    scale?: number;
    depthOfField?: number;
    glow?: number;
    grain?: number;
    vignette?: number;
    intro?: boolean;
    mouseInteraction?: boolean;
    mouseStrength?: number;
    attractCursor?: boolean;
    parallax?: number;
    pulseOnClick?: boolean;
    holdToGather?: boolean;
    paused?: boolean;
    dpr?: number;
    onError?: (error: Error) => void;
    className?: string;
    style?: CSSProperties;
  }
  const AeroShards: ComponentType<AeroShardsProps>;
  export default AeroShards;
}

declare module "*/vendor/ActivityRibbonOrig.jsx" {
  import type { ComponentType } from "react";
  export interface ActivityRibbonPoint {
    label: string;
    value: number;
  }
  export interface ActivityRibbonOrigProps {
    data?: ActivityRibbonPoint[];
    label?: string;
    unit?: string;
    index?: number;
    defaultIndex?: number;
    onIndexChange?: (index: number, item: ActivityRibbonPoint) => void;
    formatValue?: (value: number) => string;
    color?: string;
    width?: number | string;
    height?: number;
    strokeWidth?: number;
    rounded?: boolean;
    showGrid?: boolean;
    showDelta?: boolean;
    showRange?: boolean;
    className?: string;
  }
  const ActivityRibbonOrig: ComponentType<ActivityRibbonOrigProps>;
  export default ActivityRibbonOrig;
}

declare module "*/vendor/AnimatedListOrig.jsx" {
  import type { CSSProperties, ComponentType, ReactNode } from "react";
  export interface AnimatedListEntry {
    id?: string | number;
    icon?: ReactNode;
    image?: string;
    title: string;
    description?: string;
    meta?: string;
  }
  export interface AnimatedListOrigProps {
    items?: Array<string | AnimatedListEntry>;
    onItemSelect?: (item: string | AnimatedListEntry, index: number) => void;
    renderItem?: (item: string | AnimatedListEntry, index: number, selected: boolean) => ReactNode;
    initialSelectedIndex?: number;
    selectOnHover?: boolean;
    enableArrowNavigation?: boolean;
    loop?: boolean;
    animation?: "pop" | "slide" | "fade" | "none";
    animateOnce?: boolean;
    stagger?: number;
    showGradients?: boolean;
    fadeSize?: number;
    displayScrollbar?: boolean;
    frame?: boolean;
    theme?: "dark" | "light";
    accentColor?: string;
    radius?: number;
    gap?: number;
    width?: number | string;
    maxHeight?: number | string;
    className?: string;
    itemClassName?: string;
    style?: CSSProperties & Record<string, string | number | undefined>;
  }
  const AnimatedListOrig: ComponentType<AnimatedListOrigProps>;
  export default AnimatedListOrig;
}

declare module "*/vendor/FoldSendOrig.jsx" {
  import type { ComponentType } from "react";
  export interface FoldSendOrigProps {
    onSend?: () => void | Promise<unknown>;
    onSuccess?: () => void;
    onError?: (reason: unknown) => void;
    label?: string;
    pendingLabel?: string;
    successLabel?: string;
    retryLabel?: string;
    background?: string;
    color?: string;
    successColor?: string;
    errorColor?: string;
    width?: number;
    height?: number;
    radius?: number;
    foldDuration?: number;
    flightDuration?: number;
    resetDelay?: number;
    disabled?: boolean;
    className?: string;
  }
  const FoldSendOrig: ComponentType<FoldSendOrigProps>;
  export default FoldSendOrig;
}
