/*
 * File:            FactorizationMachineStochasticGradientOnlineNegativesTest.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2013 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.algorithm.IterativeAlgorithm;
import gov.sandia.cognition.algorithm.event.AbstractIterativeAlgorithmListener;
import gov.sandia.cognition.learning.data.DatasetUtil;
import gov.sandia.cognition.learning.data.DefaultInputOutputPair;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.scalar.ClipFunction;
import gov.sandia.cognition.learning.performance.MeanSquaredErrorEvaluator;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorFactory;

import java.text.DecimalFormat;
import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.Test;

import static org.junit.Assert.*;

/**
 * Unit tests for class {@link CatalogSensitiveMissingSampleGenerator}.
 * 
 * @author  Parmeshwar Khurd
 * @since   3.4.0
 */
public class CatalogSensitiveMissingSampleGeneratorTest
    extends Object
{
    protected final NumberFormat NUMBER_FORMAT = new DecimalFormat("0.0000");
    protected Random random = new Random(47474747);
    
    /**
     * Creates a new test.
     */
    public CatalogSensitiveMissingSampleGeneratorTest()
    {
        super();
    }
    
    /**
     * Test of constructors of class FactorizationMachineStochasticGradient.
     */
    @Test
    public void testConstructors()
    {
    	double missingValue = 0.0;
        double missingSampleWeight = 1.0;
        int missingSampleSize = 1;
        boolean allowCollisions = false;
        Map<Integer, List<Integer>> countryCatalogMap = new HashMap<Integer, List<Integer>>(1);
        int itemOffset = 2;
        int itemIndexerSize = 2;
        int historyOffset = 0;
        int countryIndexerSize = 1;
        int countryOffset = 2*2;
        List<Integer> a = new ArrayList<Integer>();
        a.add(0);
        a.add(1);
        countryCatalogMap.put(0, a);
        CatalogSensitiveMissingSampleGenerator instance = new CatalogSensitiveMissingSampleGenerator(
                missingValue,
                missingSampleWeight,
                missingSampleSize,
                random,
                allowCollisions,
                countryCatalogMap,
                itemOffset,
                itemIndexerSize,
                historyOffset,
                countryIndexerSize,
                countryOffset);
        assertEquals(missingValue, instance.getMissingValue(), 0.0);
        assertEquals(missingSampleWeight, instance.getMissingSampleWeight(), 0.0);
        assertEquals(missingSampleSize, instance.getMissingSampleSize());
        assertEquals(itemOffset, instance.getItemOffset());
        assertEquals(itemIndexerSize, instance.getItemIndexerSize());
        assertEquals(historyOffset, instance.getHistoryOffset());
        assertEquals(countryIndexerSize, instance.getCountryIndexerSize());        
        assertEquals(countryOffset, instance.getCountryOffset());
        assertEquals(allowCollisions, instance.isAllowCollisions());
        assertSame(random, instance.getRandom());
        
        // No negative item offset.
        boolean exceptionThrown = false;
        try
        {
        	itemOffset = -1;
            instance = new CatalogSensitiveMissingSampleGenerator(
                    missingValue,
                    missingSampleWeight,
                    missingSampleSize,
                    random,
                    allowCollisions,
                    countryCatalogMap,
                    itemOffset,
                    itemIndexerSize,
                    historyOffset,
                    countryIndexerSize,
                    countryOffset);
        }
        catch (IllegalArgumentException e)
        {
            exceptionThrown = true;
        }
        finally
        {
            assertTrue(exceptionThrown);
        }
        
    }    

    /**
     * Test of sample generation method, of class CatalogSensitiveMissingSampleGenerator.
     */
    @Test
    public void testSampleGeneration()
    {
    	double missingValue = 0.0;
        double missingSampleWeight = 1.0;
        int missingSampleSize = 1;
        boolean allowCollisions = false;
        Map<Integer, List<Integer>> countryCatalogMap = new HashMap<Integer, List<Integer>>(2);
        int itemIndexerSize = 4;
        int itemOffset = itemIndexerSize;
        int historyOffset = 0;
        int countryIndexerSize = 2;
        int countryOffset = 2*itemIndexerSize;
        
        List<Integer> a = new ArrayList<Integer>();
        for(int i=0; i<itemIndexerSize; i++) {
        	a.add(i);
        }
        countryCatalogMap.put(0, a);
        
        List<Integer> b = new ArrayList<Integer>();
        for(int i=0; i<itemIndexerSize-1; i++) {
        	b.add(i);
        }
        countryCatalogMap.put(1, b);
        
        CatalogSensitiveMissingSampleGenerator instance = new CatalogSensitiveMissingSampleGenerator(
                missingValue,
                missingSampleWeight,
                missingSampleSize,
                random,
                allowCollisions,
                countryCatalogMap,
                itemOffset,
                itemIndexerSize,
                historyOffset,
                countryIndexerSize,
                countryOffset);
    	
        int positiveItemIndex = 0;
        int countryIndex = 0;
        Vector tmp = VectorFactory.getSparseDefault().createVector(2*instance.getItemIndexerSize() + instance.getCountryIndexerSize());
        for(int i = instance.getItemOffset(); i < instance.getItemOffset() + instance.getItemIndexerSize(); i++) {
        	tmp.set(i, 0.0);
        }
        tmp.set(instance.getItemOffset() + positiveItemIndex, 1.0);
        //no history
        for(int i = instance.getHistoryOffset(); i < instance.getHistoryOffset() + instance.getItemIndexerSize(); i++) {
        	tmp.set(i, 0.0);
        }
        for(int i = instance.getCountryOffset(); i < instance.getCountryIndexerSize() + instance.getCountryOffset(); i++) {
        	tmp.set(i, 0.0);
        }
        tmp.set(instance.getCountryOffset() + countryIndex, 1.0);        
        InputOutputPair<? extends Vector, Double> positiveExample = DefaultInputOutputPair.create(tmp, 1.0);        
        
    	List<InputOutputPair<? extends Vector, Double>> missingSamples = instance.getMissingSamplesPerUser(positiveExample);
    	assertTrue(missingSamples.size()==missingSampleSize); // can below missingSampleSize, but unlikely
    	InputOutputPair<? extends Vector, Double> negativeSample = missingSamples.get(0);
    	Vector negativeVector = negativeSample.getFirst();
    	Double negativeLabel = negativeSample.getSecond();
    	assertEquals(negativeLabel, missingValue, 0.0);
    	for(int i = instance.getItemOffset(); i < instance.getItemOffset() + instance.getItemIndexerSize(); i++) {
    		if(negativeVector.get(i)>0) {
    			int negativeItemIndex = i - instance.getItemOffset();
    			System.out.println("Positive,negative: " + positiveItemIndex + "," + negativeItemIndex);
    			assertTrue(negativeItemIndex != positiveItemIndex);
    		}
    	}
    }
    
}