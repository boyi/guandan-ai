#[cfg(feature = "python")]
mod bindings;
mod game;
#[cfg(any(feature = "python", test))]
mod remaining;
mod rules;
#[cfg(test)]
mod tests;
