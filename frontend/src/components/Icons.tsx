/** One small stroke-icon set (20x20, currentColor) used across the app, so
 * pages don't each carry their own copy-pasted inline SVGs. */
import { ReactNode } from "react";

interface IconProps {
  className?: string;
}

function Svg({ className, children }: IconProps & { children: ReactNode }) {
  return (
    <svg
      className={className}
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {children}
    </svg>
  );
}

export const DotsIcon = ({ className }: IconProps) => (
  <svg className={className} viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
    <circle cx="10" cy="4.5" r="1.45" />
    <circle cx="10" cy="10" r="1.45" />
    <circle cx="10" cy="15.5" r="1.45" />
  </svg>
);

export const PencilIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M12.6 4.4l3 3M4 16l.7-3.1L13.6 4a1.4 1.4 0 012 0l.4.4a1.4 1.4 0 010 2L7.1 15.3 4 16z" /></Svg>
);

export const PinIcon = ({ className, filled }: IconProps & { filled?: boolean }) => (
  <svg className={className} viewBox="0 0 20 20" fill={filled ? "currentColor" : "none"} stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M12.2 3.3l4.5 4.5-2 .7-2.6 3.4.3 3.1-1 1-3-3-4.4 4.4M8.6 6.7l-2.7.2-.9.9 4.6 4.6.9-.9.2-2.7" />
    <path d="M12.2 3.3l-.9.9-.2 2.7" />
  </svg>
);

export const DownloadIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M10 3.5v8.8M6.4 9.2l3.6 3.6 3.6-3.6M4 16.5h12" /></Svg>
);

export const TrashIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M4 6h12M8 6V4.4c0-.5.4-.9.9-.9h2.2c.5 0 .9.4.9.9V6M5.6 6l.7 9.6c0 .5.5.9 1 .9h5.4c.5 0 1-.4 1-.9L14.4 6M8.4 9v4.4M11.6 9v4.4" /></Svg>
);

export const CopyIcon = ({ className }: IconProps) => (
  <Svg className={className}><rect x="7" y="7" width="9" height="9" rx="1.8" /><path d="M13 7V5.6c0-.9-.7-1.6-1.6-1.6H5.6C4.7 4 4 4.7 4 5.6v5.8C4 12.3 4.7 13 5.6 13H7" /></Svg>
);

export const CheckIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M4.5 10.5l3.4 3.4 7.6-8" /></Svg>
);

export const SearchIcon = ({ className }: IconProps) => (
  <Svg className={className}><circle cx="9" cy="9" r="5.6" /><path d="M17 17l-3.6-3.6" /></Svg>
);

export const CloseIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M5 5l10 10M15 5L5 15" /></Svg>
);

export const FileIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M6.5 3.5h5l3 3v9a1 1 0 01-1 1h-7a1 1 0 01-1-1v-11a1 1 0 011-1z" /><path d="M11.5 3.5v3h3" /></Svg>
);

export const ChevronLeftIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M12 4.5L6.5 10l5.5 5.5" /></Svg>
);

export const ChatIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M4 5.6C4 4.7 4.7 4 5.6 4h8.8c.9 0 1.6.7 1.6 1.6v6.2c0 .9-.7 1.6-1.6 1.6H9l-3.6 3v-3H5.6C4.7 13.4 4 12.7 4 11.8V5.6z" /></Svg>
);

export const ShieldCheckIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M10 3l5.6 2v4.6c0 3.4-2.4 5.9-5.6 7.4-3.2-1.5-5.6-4-5.6-7.4V5L10 3z" /><path d="M7.4 9.9l1.9 1.9 3.4-3.6" /></Svg>
);

export const AlertIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M10 3.4l7 12.4H3L10 3.4z" /><path d="M10 8.4v3.2M10 13.6v.1" /></Svg>
);

export const RefreshIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M15.6 7.6A6 6 0 005 7M4.4 12.4A6 6 0 0015 13" /><path d="M15.8 3.8v3.8h-3.8M4.2 16.2v-3.8h3.8" /></Svg>
);

export const SparkIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M10 3.2l1.5 4.3 4.3 1.5-4.3 1.5L10 14.8l-1.5-4.3L4.2 9l4.3-1.5L10 3.2zM15.6 13.6l.6 1.6 1.6.6-1.6.6-.6 1.6-.6-1.6-1.6-.6 1.6-.6.6-1.6z" /></Svg>
);

export const DatabaseIcon = ({ className }: IconProps) => (
  <Svg className={className}><ellipse cx="10" cy="5.4" rx="5.6" ry="2.2" /><path d="M4.4 5.4v9.2c0 1.2 2.5 2.2 5.6 2.2s5.6-1 5.6-2.2V5.4M4.4 10c0 1.2 2.5 2.2 5.6 2.2s5.6-1 5.6-2.2" /></Svg>
);

export const ClockIcon = ({ className }: IconProps) => (
  <Svg className={className}><circle cx="10" cy="10" r="6.6" /><path d="M10 6.4V10l2.6 1.6" /></Svg>
);

export const FilterIcon = ({ className }: IconProps) => (
  <Svg className={className}><path d="M3.5 5.5h13M6 10h8M8.5 14.5h3" /></Svg>
);

export type Modality = "text" | "image" | "pdf" | "structured";

export const MODALITY_LABEL: Record<Modality, string> = {
  pdf: "PDF",
  image: "Image",
  structured: "Table",
  text: "Text",
};

export function ModalityIcon({ modality, className }: { modality: Modality; className?: string }) {
  switch (modality) {
    case "pdf":
      return <Svg className={className}><path d="M5.5 3.3h6.3L14.5 6v10.7h-9V3.3z" /><path d="M11.8 3.3V6h2.7" /></Svg>;
    case "image":
      return <Svg className={className}><rect x="3.3" y="4.4" width="13.4" height="11.2" rx="1.6" /><circle cx="7.3" cy="8.2" r="1.3" /><path d="M3.8 14.2l3.8-3.8 2.4 2.4 3-3 3.2 3.2" /></Svg>;
    case "structured":
      return <Svg className={className}><rect x="3.3" y="4" width="13.4" height="12" rx="1.4" /><path d="M3.3 8.6h13.4M8.4 4v12" /></Svg>;
    default:
      return <Svg className={className}><path d="M5 3.3h10v13.4H5V3.3z" /><path d="M7.4 7.4h5.2M7.4 10h5.2M7.4 12.6h3.2" /></Svg>;
  }
}
