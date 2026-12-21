// Letters and digits that are hard to confuse when read aloud or typed from a message: no 0/O, 1/l/I.
const ALPHABET = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/** A random temporary password. Uses the browser's cryptographic generator, without modulo bias. */
export function generatePassword(length = 16, random: (a: Uint8Array) => void = (a) => crypto.getRandomValues(a)): string {
  const limit = 256 - (256 % ALPHABET.length); // bytes at or above this would favour the first letters
  let out = "";
  const buf = new Uint8Array(length * 2);
  while (out.length < length) {
    random(buf);
    for (const b of buf) {
      if (b < limit && out.length < length) out += ALPHABET[b % ALPHABET.length];
    }
  }
  return out;
}

/** Mirrors the server's rule so a person gets the message before sending. The server stays the authority. */
export function passwordProblem(password: string, email = ""): string | null {
  if (password.length < 10) return "Use at least 10 characters.";
  if (new TextEncoder().encode(password).length > 72) return "That password is too long (72 bytes at most).";
  const lower = password.trim().toLowerCase();
  if (email && (lower === email.toLowerCase() || lower === email.split("@")[0].toLowerCase())) return "The password must not be the same as the email address.";
  if (new Set(password).size < 4) return "That password is too repetitive. Use a mix of different characters.";
  return null;
}
