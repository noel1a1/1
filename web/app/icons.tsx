/** Small line icons, drawn here so that nothing is loaded from elsewhere. */
const PATHS = {
  chat: "M4 5h16v11H9l-5 4zM8 9h8M8 12h5",
  cases: "M4 7h16v13H4zM9 7V4h6v3M4 12h16",
  console: "M4 13h6V4H4zM14 20h6v-9h-6zM4 20h6v-3H4zM14 7h6V4h-6z",
  out: "M10 4H5v16h5M14 8l4 4-4 4M18 12H9",
  photo: "M4 7h4l2-3h4l2 3h4v12H4zM12 16a3.5 3.5 0 100-7 3.5 3.5 0 000 7",
  bill: "M6 3h12v18l-3-2-3 2-3-2-3 2zM9 8h6M9 12h6",
  voice: "M12 3a3 3 0 013 3v5a3 3 0 01-6 0V6a3 3 0 013-3zM5 11a7 7 0 0014 0M12 18v3",
  send: "M4 12l16-8-6 16-3-7z",
  person: "M12 12a4 4 0 100-8 4 4 0 000 8zM4 21c0-4 4-6 8-6s8 2 8 6",
  clock: "M12 21a9 9 0 100-18 9 9 0 000 18zM12 7v5l3 2",
  check: "M4 12l5 5L20 6",
  alert: "M12 3l10 18H2zM12 10v5M12 18v.01",
  coin: "M12 21a9 9 0 100-18 9 9 0 000 18zM9 8h6M9 11h6M9 8c5 0 5 6 0 6l5 4",
  tag: "M3 12V4h8l10 10-8 7zM7.5 8v.01",
  eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 15a3 3 0 100-6 3 3 0 000 6",
  box: "M3 8l9-5 9 5v9l-9 5-9-5zM3 8l9 5 9-5M12 13v9",
  shield: "M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6z",
  stop: "M7 7h10v10H7z",
} as const;
export type IconName = keyof typeof PATHS;

export function Icon({ name }: { name: IconName }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={PATHS[name]} />
    </svg>
  );
}

// Amazon Berkeley Objects, CC BY 4.0. See data/demo/catalogue.yaml.
const PHOTOS: Record<string, string> = {
  "ceramic coffee mug": "mug", "wireless earbuds charging case": "earbuds", "glass water bottle": "bottle", "table lamp": "lamp", "dinner plate": "plate",
};

/** The shop's own photo of a product, or a parcel when it has none. */
export function Product({ name }: { name: string }) {
  return <span className="product">{PHOTOS[name] ? <img src={`/products/${PHOTOS[name]}.jpg`} alt="" /> : <Icon name="box" />}</span>;
}
