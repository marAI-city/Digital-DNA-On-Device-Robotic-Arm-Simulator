import type { NeuromodulationSignal, ScenarioId, TrialMetrics } from '../types';

/**
 * 100% Client-Side, Zero-API-Key Korean/English Natural-Language-to-Neuromodulation Codec.
 * Maps human natural-language feedback directly into structured neuromodulation vectors
 * for immediate Digital DNA memory/prior updates — zero cloud calls, zero runtime LLMs.
 */
export function parseNaturalLanguageToNeuromod(
  rawText: string,
  activeScenario: ScenarioId
): NeuromodulationSignal {
  const text = rawText.trim();
  const lower = text.toLowerCase();

  const hasKo = /[가-힣]/.test(text);
  const hasEn = /[a-z]/i.test(text);
  const language: 'ko' | 'en' | 'mixed' = hasKo && hasEn ? 'mixed' : hasKo ? 'ko' : 'en';

  // Intensity multiplier from Korean & English modifiers
  let intensity = 1.0;
  if (/(아주|매우|엄청|완전|훨씬|많이|극도로|very|extremely|much|way|super|really)/i.test(lower)) {
    intensity = 1.45;
  } else if (/(살짝|조금|약간|소폭|slightly|a bit|a little|somewhat)/i.test(lower)) {
    intensity = 0.6;
  }

  let spinBiasDelta = 0;
  let dampingDelta = 0;
  let massMultiplierBias = 0;
  let speedScaleDelta = 0;
  let frictionOverride: number | null = null;
  let frictionDelta = 0;
  const matchedRules: string[] = [];

  // --- 1. Surface / Friction hints (Scenario 3: Curling & general) ---
  if (/(얼음|빙판|아이스|미끄러|ice|icy|slippery|frictionless)/i.test(lower)) {
    frictionOverride = 0.085;
    matchedRules.push('surface:ice');
  } else if (/(고무|러버|매트|뻑뻑|마찰이\s*크|마찰이\s*높|rubber|mat|sticky|rough|high friction)/i.test(lower)) {
    frictionOverride = 0.48;
    matchedRules.push('surface:rubber');
  } else if (/(나무|우드|목재|wood|wooden)/i.test(lower)) {
    frictionOverride = 0.25;
    matchedRules.push('surface:wood');
  }

  // Impulse strength hints (softly vs harder)
  if (/(살살|약하게|가볍게|조심해서\s*쳐|약한\s*힘|softly|gently|lightly|tap|less force|weaker)/i.test(lower)) {
    if (activeScenario === 'curling') {
      if (frictionOverride === null) {
        frictionDelta -= 0.14 * intensity;
      } else {
        frictionOverride = Math.max(0.055, frictionOverride - 0.004 * (intensity - 1));
      }
      matchedRules.push('impulse:softer');
    } else if (activeScenario === 'baseball') {
      dampingDelta += 0.55 * intensity;
      matchedRules.push('catch:soft_damping');
    }
  }

  if (/(세게|강하게|더\s*멀리|힘껏|힘주어|harder|stronger|further|more force|push harder)/i.test(lower)) {
    if (activeScenario === 'curling') {
      frictionDelta += 0.15 * intensity;
      matchedRules.push('impulse:stronger');
    } else {
      speedScaleDelta += 0.15 * intensity;
      matchedRules.push('speed:faster');
    }
  }

  // --- 2. Baseball Spin / Direction / Soft-Catch hints ---
  if (/(오른쪽|우측|\+y|right\b|to the right)/i.test(lower)) {
    spinBiasDelta += 1.6 * intensity;
    matchedRules.push('spin:right(+Y)');
  }
  if (/(왼쪽|좌측|-y|left\b|to the left)/i.test(lower)) {
    spinBiasDelta -= 1.6 * intensity;
    matchedRules.push('spin:left(-Y)');
  }
  if (/(휘어|커브|스핀|변화구|curve|spin|magnus|drift)/i.test(lower) && spinBiasDelta === 0) {
    spinBiasDelta += 1.8 * intensity;
    matchedRules.push('spin:curve_generic');
  }
  if (/(부드럽게|쿠션|흡수|충격|튀어|튕겨|빼면서|soft\s*catch|cushion|absorb|damp|bounce|rebound|retract)/i.test(lower)) {
    dampingDelta += 0.65 * intensity;
    matchedRules.push('impedance:soft_catch');
  }

  // --- 3. Slosh Cup / Payload Mass / Speed hints ---
  if (/(무거|무겁|질량|묵직|처져|쳐져|heavy|heavier|weight|mass|sagging|payload)/i.test(lower)) {
    massMultiplierBias += 0.65 * intensity;
    matchedRules.push('mass:heavier');
  }
  if (/(가벼|가볍|light\b|lighter)/i.test(lower) && activeScenario === 'slosh_cup') {
    massMultiplierBias -= 0.35 * intensity;
    matchedRules.push('mass:lighter');
  }
  if (/(천천히|느리게|조심|출렁|넘쳐|쏟아|흘려|slow|slower|careful|slosh|spill|steady|smooth)/i.test(lower)) {
    speedScaleDelta -= 0.22 * intensity;
    dampingDelta += 0.3 * intensity;
    matchedRules.push('motion:anti_slosh_slow');
  }

  // Build crisp neuromodulation vector badges for HUD display
  const summaryBadges: string[] = [];
  if (spinBiasDelta !== 0) summaryBadges.push(`spin_bias: ${spinBiasDelta > 0 ? '+' : ''}${spinBiasDelta.toFixed(2)}`);
  if (dampingDelta !== 0) summaryBadges.push(`damping: +${dampingDelta.toFixed(2)}`);
  if (massMultiplierBias !== 0) summaryBadges.push(`mass_bias: ${massMultiplierBias > 0 ? '+' : ''}${massMultiplierBias.toFixed(2)}kg`);
  if (speedScaleDelta !== 0) summaryBadges.push(`speed_scale: ${speedScaleDelta > 0 ? '+' : ''}${speedScaleDelta.toFixed(2)}`);
  if (frictionOverride !== null) {
    summaryBadges.push(`mu_prior: ${frictionOverride.toFixed(3)}`);
  } else if (frictionDelta !== 0) {
    summaryBadges.push(`mu_delta: ${frictionDelta > 0 ? '+' : ''}${frictionDelta.toFixed(2)}`);
  }

  if (summaryBadges.length === 0) {
    summaryBadges.push('neuromod: neutral (no physics keyword matched)');
  }

  return {
    sourceText: text,
    language,
    spinBiasDelta: Number(spinBiasDelta.toFixed(3)),
    dampingDelta: Number(dampingDelta.toFixed(3)),
    massMultiplierBias: Number(massMultiplierBias.toFixed(3)),
    speedScaleDelta: Number(speedScaleDelta.toFixed(3)),
    frictionOverride: frictionOverride !== null ? Number(frictionOverride.toFixed(4)) : null,
    frictionDelta: Number(frictionDelta.toFixed(3)),
    matchedRules,
    summaryBadges
  };
}

/**
 * Generates a concise proactive diagnostic question from the NPC robot when error/uncertainty is high.
 */
export function generateNpcInquiry(metrics: TrialMetrics, lang: 'ko' | 'en'): string | null {
  if (metrics.success && metrics.taskErrorCm < 5.5 && metrics.spillCount === 0) {
    return null;
  }

  if (metrics.scenario === 'baseball') {
    const spin = metrics.discrepancy.observedSpinAccelY ?? 0;
    const impact = metrics.peakImpactN;
    if (lang === 'ko') {
      return `Trial ${metrics.trialIndex} 진단: 궤적 오차 ${metrics.taskErrorCm.toFixed(1)} cm (피크 충격 ${impact.toFixed(1)} N). 공이 ${spin >= 0 ? '오른쪽(+Y)' : '왼쪽(-Y)'}으로 휘어지는 스핀(${spin.toFixed(2)} m/s²)을 감지했습니다. 추가로 보정할 스핀 방향이나 부드러운 캐치(쿠션) 힌트가 있나요?`;
    }
    return `Trial ${metrics.trialIndex} Diagnosis: Intercept error ${metrics.taskErrorCm.toFixed(1)} cm (peak impact ${impact.toFixed(1)} N). Detected lateral Magnus spin (${spin.toFixed(2)} m/s²). Any hint on curve direction or soft-catch damping?`;
  }

  if (metrics.scenario === 'slosh_cup') {
    const estM = metrics.estimatedPhysics.payloadMassKg;
    if (lang === 'ko') {
      return `Trial ${metrics.trialIndex} 진단: 최대 출렁임 ${metrics.maxSloshDeg.toFixed(1)}° (흘림 ${metrics.spillCount}회). 예상보다 컵이 무거워(추정 ${estM.toFixed(2)} kg) 처짐과 진동이 발생했습니다. "무거워, 천천히 옮겨"처럼 힌트를 주시면 즉시 반영합니다.`;
    }
    return `Trial ${metrics.trialIndex} Diagnosis: Max slosh ${metrics.maxSloshDeg.toFixed(1)}° (${metrics.spillCount} spills). Payload feels heavier (~${estM.toFixed(2)} kg) than prior. Give a hint like "Cup is heavy, move slowly" to modulate immediately.`;
  }

  // Curling
  const over = metrics.discrepancy.overshootM ?? 0;
  const dirKo = over > 0 ? '과하게 멀리(오버슈트)' : '목표에 못 미쳐(언더슈트)';
  const dirEn = over > 0 ? 'overshot' : 'undershot';
  if (lang === 'ko') {
    return `Trial ${metrics.trialIndex} 진단: 퍽이 ${dirKo} 정지했습니다 (오차 ${metrics.taskErrorCm.toFixed(1)} cm). 역산 마찰계수 μ̂=${metrics.estimatedPhysics.frictionMu.toFixed(3)}. 바닥 재질 힌트(예: "얼음판이야 살살 쳐" / "고무매트야 세게 쳐")를 알려주시겠어요?`;
  }
  return `Trial ${metrics.trialIndex} Diagnosis: Puck ${dirEn} the bullseye by ${metrics.taskErrorCm.toFixed(1)} cm (inferred μ̂=${metrics.estimatedPhysics.frictionMu.toFixed(3)}). Tell me the surface (e.g., "Surface is ice, hit very softly")?`;
}
