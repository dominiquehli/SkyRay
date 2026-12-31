//
// Created by Dominique H. Li on 24/02/2024.
//
#pragma once

template<class T = double>
struct Score {
  mutable T max = 0;
  mutable T min = 0;
  mutable T sum = 0;
};
