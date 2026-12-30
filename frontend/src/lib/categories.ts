import {
  BookOpen,
  Briefcase,
  Car,
  Dumbbell,
  Gamepad2,
  HeartPulse,
  Home,
  Laptop,
  PawPrint,
  Shirt,
  ShoppingBasket,
  Sparkles,
  Tag,
  type LucideIcon,
} from "lucide-react";

export const CATEGORY_ICONS: Record<string, LucideIcon> = {
  Automotive: Car,
  "Beauty & Personal Care": Sparkles,
  Books: BookOpen,
  Electronics: Laptop,
  Fashion: Shirt,
  "Grocery & Food": ShoppingBasket,
  "Health & Wellness": HeartPulse,
  "Home & Kitchen": Home,
  "Office Supplies": Briefcase,
  "Pet Supplies": PawPrint,
  "Sports & Outdoors": Dumbbell,
  "Toys & Games": Gamepad2,
};

export function getCategoryIcon(category: string): LucideIcon {
  return CATEGORY_ICONS[category] || Tag;
}

export function formatPercent(val: number | undefined | null, digits = 1): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatINR(val: number | undefined | null): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(val);
}

export function shortCategory(cat: string): string {
  return cat
    .replace("Beauty & Personal Care", "Beauty & Care")
    .replace("Sports & Outdoors", "Sports")
    .replace("Health & Wellness", "Health")
    .replace("Home & Kitchen", "Home & Kitch.")
    .replace("Office Supplies", "Office")
    .replace("Pet Supplies", "Pet Supp.")
    .replace("Grocery & Food", "Grocery");
}
