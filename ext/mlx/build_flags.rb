# frozen_string_literal: true

module MLXBuildFlags
  # mkmf often includes $(optflags) in CFLAGS but leaves CXXFLAGS empty.
  # Only inherit the optimization level. C-only options and fast-math can
  # change the compiler diagnostics or the numerical behavior of the binding.
  LEVEL = /\A-O(?:[0-3gsz])?\z/

  def self.cxxflags(cxxflags, cppflags:, optflags:, environment: nil)
    # Some mkmf versions ignore CXXFLAGS from the environment, even if
    # neither Ruby nor --with-cxxflags supplied a value.
    flags = (cxxflags.to_s.strip.empty? ? environment : cxxflags).to_s.dup
    supplied = "#{cppflags} #{flags}".split
    unless supplied.any? { |arg| LEVEL.match?(arg) || %w[-Ofast $(optflags) ${optflags}].include?(arg) }
      level = optflags.to_s.split.reverse.find { |arg| LEVEL.match?(arg) }
      flags << " " << (level || "-O2")
    end
    flags << " -std=c++20"
    flags.strip
  end
end
